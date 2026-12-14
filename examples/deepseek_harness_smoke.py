"""Run a real, installed dsh headless Agent against the simulator.

Optional integration smoke; Node/dsh are not simulator runtime dependencies.
Only dsh executes its read-only glob/read tools in an isolated fixture directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

from progllm_sim.repl import ControlClient

MARKER = "PROGLLM_HARNESS_REAL_READ"


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def wait_until(check, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise RuntimeError("Timed out waiting for service/request admission")


def events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run(args):
    output = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="progllm-dsh-"))
    output.mkdir(parents=True, exist_ok=True)
    expect(not (output / "interactions.sqlite3").exists(), "Use a fresh output directory")
    project = output / "project"
    project.mkdir(exist_ok=True)
    (project / "README.md").write_text(
        f"# Harness integration fixture\nRead by real DeepSeek Harness tools.\nMarker: {MARKER}\n",
        encoding="utf-8",
    )
    (project / "pyproject.toml").write_text(
        '[project]\nname="harness-integration-fixture"\nversion="0.0.1"\n', encoding="utf-8"
    )
    (output / "greeting.txt").write_text("Configured harness greeting.\n", encoding="utf-8")
    config = output / "simulator.toml"
    config.write_text(
        'mode="hybrid"\nstream_chunk_size=16\n'
        + ('tool_shell="powershell"\n' if os.name == "nt" else "")
        + '\n[[rules]]\nid="greeting"\n[rules.match]\nexact="hello simulator"\n[rules.response]\nfixture="greeting.txt"\n',
        encoding="utf-8",
    )
    listeners = [socket.socket(), socket.socket()]
    for listener in listeners:
        listener.bind(("127.0.0.1", 0))
    api_port, control_port = [s.getsockname()[1] for s in listeners]
    for listener in listeners:
        listener.close()
    api_url = f"http://127.0.0.1:{api_port}"
    control = ControlClient(f"http://127.0.0.1:{control_port}")
    environment = dict(os.environ)
    environment.pop("PROGLLM_CONTROL_TOKEN", None)
    environment["DSH_HOME"] = str(output / "dsh-home")
    environment["PROGLLM_HARNESS_DUMMY_KEY"] = "simulator-dummy"
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    database = output / "interactions.sqlite3"
    processes = []
    records = []

    def start_harness(case: str, task: str):
        overlay = output / f"{case}.overlay.yml"
        # JSON is a YAML subset; dsh's patch loader accepts these exact structured values.
        overlay.write_text(
            json.dumps(
                [
                    {
                        "id": "llm-pi-ai",
                        "config": {
                            "providers": {
                                "simulator": {
                                    "api": "openai-completions",
                                    "apiKeyEnv": "PROGLLM_HARNESS_DUMMY_KEY",
                                    "baseURL": api_url + "/v1",
                                    "headers": {"x-simulator-session": f"harness-{case}"},
                                    "timeoutMs": 15000,
                                    "streamIdleTimeoutMs": 15000,
                                    "retryPolicy": {"mode": "normal", "maxRetries": 0},
                                    "models": [
                                        {
                                            "id": "progllm-sim",
                                            "contextWindow": 131072,
                                            "maxTokens": 4096,
                                        }
                                    ],
                                }
                            }
                        },
                    },
                    {
                        "id": "agent-default-model",
                        "config": {"provider": "simulator", "model": "progllm-sim"},
                    },
                    *[
                        {"id": name, "disabled": True}
                        for name in (
                            "session-title-llm",
                            "llm-deepseek",
                            "llm-deepseek-account",
                            "otel",
                            "session-telemetry-otel",
                        )
                    ],
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        stdout_path, stderr_path = output / f"{case}.jsonl", output / f"{case}.stderr"
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            process = subprocess.Popen(
                [
                    args.node,
                    str(args.dsh.resolve()),
                    "headless",
                    "--patch",
                    str(overlay),
                    "--json",
                    task,
                ],
                cwd=project,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                creationflags=creationflags,
            )
        processes.append(process)
        return process, stdout_path, stderr_path

    def finish_harness(case, process, stdout_path, stderr_path, success=True):
        code = process.wait(timeout=60)
        transcript = events(stdout_path)
        final = next((e for e in reversed(transcript) if e["type"] == "final"), {})
        expect(
            (code == 0) == success,
            f"dsh {case} exit {code}: {stderr_path.read_text(encoding='utf-8')}",
        )
        if success:
            expect(
                final.get("reason", {}).get("kind") == "completed",
                f"dsh {case} did not complete: {transcript}",
            )
        recorded = control.execute(f"requests --session harness-{case}")
        captures = [
            control.execute(f"request {r['id']}") for r in sorted(recorded, key=lambda r: r["id"])
        ]
        expect(bool(captures), f"No real API requests recorded for {case}")
        for capture in captures:
            if capture["status"] == 200:
                expect(
                    capture["response_body"].endswith("data: [DONE]\n\n"), "Incomplete SSE response"
                )
        records.append(
            {
                "case": case,
                "exit_code": code,
                "interaction_ids": [c["id"] for c in captures],
                "statuses": [c["status"] for c in captures],
                "tools": [e["tool"] for e in transcript if e["type"] == "tool_call"],
                "sources": [c["decision"]["source"] for c in captures],
                "completed": final.get("reason", {}).get("kind") == "completed",
                "marker_present": MARKER in final.get("text", ""),
            }
        )
        return transcript, final, captures

    with (output / "simulator.log").open("wb") as log:
        service = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "progllm_sim",
                "serve",
                "--config",
                str(config),
                "--db",
                str(database),
                "--port",
                str(api_port),
                "--control-port",
                str(control_port),
                "--log-level",
                "warning",
            ],
            env=environment,
            stdout=log,
            stderr=log,
            creationflags=creationflags,
        )
        try:

            def healthy():
                expect(service.poll() is None, "Simulator exited during startup")
                try:
                    with urlopen(api_url + "/health", timeout=0.5) as response:
                        return response.status == 200
                except (URLError, TimeoutError):
                    return False

            wait_until(healthy)
            transcript, final, captures = finish_harness(
                "explore", *start_harness("explore", "briefly explore this project")
            )
            expect(
                [e["tool"] for e in transcript if e["type"] == "tool_call"] == ["glob", "read"],
                "Exploration did not use real filesystem tools",
            )
            expect(
                all(e["status"] == "completed" for e in transcript if e["type"] == "tool_result"),
                "An actual tool failed",
            )
            expect(
                MARKER in final["text"] and len(captures) == 3,
                "Real README contents did not reach the final assistant reply",
            )
            _, final, captures = finish_harness(
                "fixture", *start_harness("fixture", "hello simulator")
            )
            expect(
                final["text"].strip() == "Configured harness greeting."
                and captures[0]["decision"].get("selected_rule") == "greeting",
                "Fixture matching failed through the real harness",
            )
            control.execute("pause")
            process, stdout, stderr = start_harness("override", "intervention request")
            try:
                waiting = wait_until(lambda: control.execute("stats")["waiting"])
                iid = waiting[0]["interaction"]
                expect(
                    control.execute(f"request {iid}")["status"] is None,
                    "Paused request was not inspectable",
                )
                operation = control.execute(
                    f"override request:{iid} "
                    + shlex.quote('{"content":"Controlled harness response."}')
                )
                control.execute("step 1")
                _, final, captures = finish_harness("override", process, stdout, stderr)
                expect(
                    final["text"] == "Controlled harness response.",
                    "Explicit override did not reach the real Agent",
                )
                expect(
                    captures[0]["decision"]["controls"] == [operation["control"]],
                    "Override audit does not identify the applied control",
                )
            finally:
                control.execute("resume")
            control.execute(
                "inject next "
                + shlex.quote('{"status":503,"message":"Harness smoke injected outage"}')
            )
            transcript, final, captures = finish_harness(
                "http-error", *start_harness("http-error", "injected error request"), success=False
            )
            expect(
                captures[0]["status"] == 503
                and final.get("reason", {}).get("kind") == "error"
                and final["reason"].get("error", {}).get("status") == 503,
                "The harness did not report the injected HTTP error",
            )
            report = {
                "dsh_version": subprocess.check_output(
                    [args.node, str(args.dsh.resolve()), "--version"], text=True
                ).strip(),
                "node_version": subprocess.check_output(
                    [args.node, "--version"], text=True
                ).strip(),
                "platform": sys.platform,
                "cases": records,
                "output": str(output),
            }
            (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
            if service.poll() is None:
                service.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
                try:
                    service.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait(timeout=5)
    # Verify the database is independently readable after both planes shut down.
    with sqlite3.connect(database) as db:
        expect(
            db.execute("SELECT COUNT(*) FROM interactions WHERE status IS NULL").fetchone()[0] == 0,
            "Incomplete capture remained",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dsh", type=Path, required=True, help="Installed @deepseek-ai/dsh/lib/bin.js"
    )
    parser.add_argument("--node", default="node", help="Supported Node executable")
    parser.add_argument(
        "--output", type=Path, help="Fresh directory for raw captures, dsh events, and report"
    )
    run(parser.parse_args())
