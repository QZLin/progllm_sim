import json
import io
import os
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest

from progllm_sim.cli import main


@pytest.fixture
def live_server(tmp_path):
    listeners = [socket.socket(), socket.socket()]
    for listener in listeners:
        listener.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in listeners]
    for listener in listeners:
        listener.close()
    config = tmp_path / "live.toml"
    config.write_text('mode="echo"\nstream_chunk_size=2\nstream_delay=0.01\n')
    env = dict(os.environ)
    env.pop("PROGLLM_CONTROL_TOKEN", None)
    with (tmp_path / "server.log").open("w+") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "progllm_sim",
                "serve",
                "--config",
                str(config),
                "--db",
                str(tmp_path / "live.sqlite3"),
                "--port",
                str(ports[0]),
                "--control-port",
                str(ports[1]),
                "--log-level",
                "warning",
            ],
            stdout=log,
            stderr=log,
            env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        try:
            api_url, control_url = [f"http://127.0.0.1:{p}" for p in ports]
            deadline = time.monotonic() + 10
            while True:
                try:
                    with httpx.Client(timeout=0.3) as client:
                        client.get(api_url + "/health").raise_for_status()
                        client.post(
                            control_url + "/commands", json={"arguments": ["stats"]}
                        ).raise_for_status()
                    break
                except httpx.HTTPError:
                    if process.poll() is not None or time.monotonic() > deadline:
                        log.seek(0)
                        pytest.fail("Server startup failed: " + log.read())
                    time.sleep(0.02)
            yield api_url, control_url, env
        finally:
            process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
                pytest.fail("Dual-port server did not shut down cleanly")
            assert process.returncode == 0


def test_real_http_stream_repl_and_journal(live_server, tmp_path):
    api_url, control_url, env = live_server
    request = {
        "model": "fake",
        "messages": [{"role": "user", "content": "streaming text"}],
        "stream": True,
    }
    with httpx.Client(timeout=5) as client:
        started = time.monotonic()
        with client.stream("POST", api_url + "/v1/chat/completions", json=request) as response:
            assert response.status_code == 200
            iid = response.headers["x-simulator-request-id"]
            iterator = response.iter_lines()
            first = next(iterator)
            assert json.loads(first[6:])["choices"][0]["delta"]["role"] == "assistant"
            assert not response.is_closed
            assert "data: [DONE]" in list(iterator)
        assert time.monotonic() - started >= 0.03
        assert client.post(api_url + "/commands", json={"arguments": ["pause"]}).status_code == 404
        assert client.post(control_url + "/v1/chat/completions", json=request).status_code == 404
    output = subprocess.run(
        [
            sys.executable,
            "-m",
            "progllm_sim",
            "repl",
            "--url",
            control_url,
            "--json",
            "--command",
            f"response {iid}",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        env=env,
    )
    assert output.returncode == 0, output.stderr
    assert json.loads(output.stdout)["response_body"].endswith("data: [DONE]\n\n")
    output = subprocess.run(
        [
            sys.executable,
            "-m",
            "progllm_sim",
            "repl",
            "--url",
            control_url,
            "--json",
            "--command",
            "please pause",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        env=env,
    )
    assert output.returncode == 2
    assert "error:" in output.stderr
    with httpx.Client(timeout=5) as client:
        stats = client.post(control_url + "/commands", json={"arguments": ["stats"]}).json()[
            "result"
        ]
        assert stats["paused"] is False
    target = tmp_path / "must-not-exist"
    script = (
        'override next \'{"content":"pipe-controlled > | # ;"}\'\n'
        + f"shell touch {target}\n"
        + "history\nquit\n"
    )
    output = subprocess.run(
        [sys.executable, "-m", "progllm_sim", "repl", "--url", control_url],
        input=script,
        capture_output=True,
        text=True,
        timeout=5,
        env=env,
    )
    assert output.returncode == 0, output.stderr
    assert "pipe-controlled" in output.stdout and "error:" in output.stderr
    assert not target.exists()
    with httpx.Client(timeout=5) as client:
        response = client.post(
            api_url + "/v1/chat/completions",
            json={
                "model": "fake",
                "messages": [{"role": "user", "content": "after cmd2 override"}],
            },
        )
        assert response.json()["choices"][0]["message"]["content"] == "pipe-controlled > | # ;"
        controls = client.post(control_url + "/commands", json={"arguments": ["controls"]}).json()[
            "result"
        ]
        assert controls[-1]["command"] == "override" and controls[-1]["status"] == "applied"


def test_cli_validate_and_invalid_config(capsys, tmp_path):
    assert main(["validate", "examples/simulator.toml"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    path = tmp_path / "bad.toml"
    path.write_text('mode="typo"')
    assert main(["validate", str(path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_repl_script_commands(monkeypatch, capsys):
    from progllm_sim.repl import ControlClient, run_repl

    monkeypatch.setattr("sys.stdin", io.StringIO("help\nplease pause\nquit\n"))
    assert run_repl(ControlClient("http://unused.invalid")) == 0
    output = capsys.readouterr()
    assert "Explicit commands" in output.out
    assert "error:" in output.err
