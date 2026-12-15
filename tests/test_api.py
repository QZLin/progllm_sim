import asyncio
import base64
import json

import pytest

from conftest import LIST, READ, SHELL, api_client, assistant, payload


@pytest.mark.smoke
async def test_echo_raw_capture_and_header_redaction(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    raw = b'{ "model":"fake", "messages":[{"role":"user", "content":"hello \\u4e16\\u754c"}] }\n'
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/chat/completions",
            content=raw,
            headers=[
                ("authorization", "Bearer TOPSECRET"),
                ("cookie", "private=SECRET"),
                ("x-api-key", "HIDDEN"),
                ("x-custom", "keep"),
                ("x-custom", "second"),
                ("x-simulator-session", "raw-test"),
            ],
        )
    assert assistant(response)["content"] == "hello 世界"
    iid = int(response.headers["x-simulator-request-id"])
    row = runtime.journal.interaction(iid)
    assert row["request_body"] == raw
    assert row["response_body"] == response.content
    assert b"hello" in row["response_body"]
    assert "TOPSECRET" not in row["request_headers"]
    assert "HIDDEN" not in row["request_headers"]
    assert json.loads(row["request_headers"]).count(["x-custom", "keep"]) == 1
    assert ["x-custom", "second"] in json.loads(row["request_headers"])
    public = runtime.journal.public(row)
    assert base64.b64decode(public["request_body_base64"]) == raw
    assert row["session"] == "raw-test"


@pytest.mark.parametrize(
    "body",
    [
        b"{bad",
        b"[]",
        b"null",
        b'"text"',
        b'{"model":"x","messages":[]}',
        b'{"model":"x","messages":[{"role":"user","content":1}]}',
        b'{"model":"x","messages":[{"role":"tool","content":"result"}]}',
        b'{"model":"x","messages":[{"role":"user","content":"x"}],"stream":"yes"}',
        b'{"model":"x","messages":[{"role":"user","content":"x"}],"tool_choice":[]}',
        b'{"model":"x","messages":[{"role":"user","content":NaN}]}',
        b"\xff",
    ],
)
async def test_invalid_requests_captured(make_runtime, body):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", content=body)
    assert response.status_code == 400
    assert "error" in response.json()
    assert (
        runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))["request_body"]
        == body
    )


async def test_health_models_not_control_and_unknown_route_captured(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        assert (await client.get("/health")).json()["status"] == "ok"
        assert (await client.get("/v1/models")).json()["data"][0]["id"] == "progllm-sim"
        assert (await client.post("/commands", json={"arguments": ["pause"]})).status_code == 404
    assert runtime.control.paused is False
    assert len(runtime.journal.rows("SELECT * FROM interactions")) == 3


async def test_body_limit_and_bad_session(make_runtime):
    runtime = make_runtime({"max_body_bytes": 10})
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload())
        assert response.status_code == 413
        response = await client.post(
            "/v1/chat/completions", json=payload(), headers={"x-simulator-session": ""}
        )
        assert response.status_code == 400


async def test_stream_text_usage_and_exact_wire_capture(make_runtime):
    runtime = make_runtime({"mode": "echo", "stream_chunk_size": 2})
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/chat/completions",
            json=payload("a世界bc", stream=True, stream_options={"include_usage": True}),
        )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content.endswith(b"data: [DONE]\n\n")
    frames = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert frames[0]["choices"][0]["delta"]["role"] == "assistant"
    assert (
        "".join(f["choices"][0]["delta"].get("content", "") for f in frames if f["choices"])
        == "a世界bc"
    )
    assert frames[-2]["choices"][0]["finish_reason"] == "stop"
    assert frames[-1]["choices"] == []
    assert frames[-1]["usage"]["total_tokens"] > 0
    iid = int(response.headers["x-simulator-request-id"])
    assert runtime.journal.interaction(iid)["response_body"] == response.content
    assert len(
        runtime.journal.rows(
            "SELECT * FROM events WHERE interaction=? AND kind='response.chunk'", (iid,)
        )
    ) >= len(frames)


@pytest.mark.smoke
async def test_stream_tool_arguments_reconstruct(make_runtime):
    runtime = make_runtime({"stream_chunk_size": 3})
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/chat/completions", json=payload("read src/main.py", [READ], stream=True)
        )
    frames = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    deltas = [f["choices"][0]["delta"] for f in frames]
    calls = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    assert calls[0]["function"]["name"] == "read_file"
    assert calls[0]["id"].startswith("call_")
    assert json.loads("".join(c["function"].get("arguments", "") for c in calls)) == {
        "file_path": "src/main.py"
    }
    assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"


async def test_api_no_local_tool_execution(make_runtime, tmp_path):
    target = tmp_path / "must-not-exist"
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post("/v1/chat/completions", json=payload(f"run touch {target}", [SHELL]))
        )
    assert message["tool_calls"][0]["function"]["name"] == "exec_command"
    assert not target.exists()


@pytest.mark.smoke
async def test_tool_choice_none_required_named(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post(
                "/v1/chat/completions", json=payload("read README.md", [READ], tool_choice="none")
            )
        )
        assert "tool_calls" not in message
        response = await client.post(
            "/v1/chat/completions", json=payload("hello", [READ], tool_choice="required")
        )
        assert response.status_code == 400
        message = assistant(
            await client.post(
                "/v1/chat/completions",
                json=payload(
                    "read README.md",
                    [READ, LIST],
                    tool_choice={"type": "function", "function": {"name": "read_file"}},
                ),
            )
        )
        assert message["tool_calls"][0]["function"]["name"] == "read_file"


async def test_parallel_sessions_do_not_share_cursors(make_runtime):
    runtime = make_runtime({"rules": [{"id": "r", "match": {}, "responses": ["one", "two"]}]})
    async with api_client(runtime) as client:
        a, b = await asyncio.gather(
            *[
                client.post(
                    "/v1/chat/completions", json=payload(), headers={"x-simulator-session": s}
                )
                for s in ("a", "b")
            ]
        )
        assert assistant(a)["content"] == assistant(b)["content"] == "one"
        a, b = await asyncio.gather(
            *[
                client.post(
                    "/v1/chat/completions", json=payload(), headers={"x-simulator-session": s}
                )
                for s in ("a", "b")
            ]
        )
        assert assistant(a)["content"] == assistant(b)["content"] == "two"
