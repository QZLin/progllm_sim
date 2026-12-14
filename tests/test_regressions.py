import json

import pytest

from conftest import READ, SHELL, api_client, assistant, command, control_client, payload, tool
from progllm_sim.config import Config
from progllm_sim.control import normalize_response, parse_tokens
from progllm_sim.journal import Journal
from progllm_sim.runtime import Runtime
from test_sequences import tool_result


async def test_single_smart_tool_call_finishes_on_result(make_runtime):
    runtime = make_runtime()
    request = payload("run pytest", [SHELL])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        request["messages"].extend(
            [
                first,
                {
                    "role": "tool",
                    "tool_call_id": first["tool_calls"][0]["id"],
                    "content": "10 tests passed",
                },
            ]
        )
        second = assistant(await client.post("/v1/chat/completions", json=request))
    assert "tool_calls" not in second
    assert "10 tests passed" in second["content"]


async def test_explicit_custom_tool_and_named_choice(make_runtime):
    runtime = make_runtime()
    calculator = tool("calculate", {"value": {"type": "integer"}}, ["value"])
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/chat/completions", json=payload("please use calculate value=4", [calculator])
        )
        assert json.loads(assistant(response)["tool_calls"][0]["function"]["arguments"]) == {
            "value": 4
        }
        response = await client.post(
            "/v1/chat/completions",
            json=payload(
                "value=5",
                [calculator],
                tool_choice={"type": "function", "function": {"name": "calculate"}},
            ),
        )
        assert json.loads(assistant(response)["tool_calls"][0]["function"]["arguments"]) == {
            "value": 5
        }


async def test_replay_stream_faults_and_missing_terminal_comparison(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as api, control_client(runtime) as control:
        response = await api.post("/v1/chat/completions", json=payload("hello", stream=True))
        await command(control, "inject", "next", '{"truncate":10}')
        replay = await command(control, "replay", response.headers["x-simulator-request-id"])
        assert len(runtime.journal.interaction(replay["interaction"])["response_body"]) == 10
    assert normalize_response(b'data: {"id":"1"}\n\ndata: [DONE]\n\n') != normalize_response(
        b'data: {"id":"1"}\n\n'
    )


@pytest.mark.parametrize("field", ["$dynamicRef", "$recursiveRef"])
async def test_external_schema_reference_variants_rejected(make_runtime, field):
    runtime = make_runtime()
    bad = tool("exec_command", **{field: "https://unused.invalid/schema"})
    async with api_client(runtime) as client:
        message = assistant(
            await client.post("/v1/chat/completions", json=payload("run pytest", [bad]))
        )
    assert "tool_calls" not in message


@pytest.mark.parametrize("role", [[], {}, None, 1])
async def test_invalid_role_type_is_400(make_runtime, role):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "fake", "messages": [{"role": role, "content": "test"}]},
        )
    assert response.status_code == 400


async def test_invalid_tool_name_in_condition_safe(make_runtime):
    runtime = make_runtime(
        {
            "rules": [
                {
                    "id": "r",
                    "match": {},
                    "conditions": {"tool_names": ["read_file"]},
                    "response": "matched",
                }
            ]
        }
    )
    invalid = {"type": "function", "function": {"name": []}}
    async with api_client(runtime) as client:
        assert assistant(
            await client.post("/v1/chat/completions", json=payload("read README.md", [invalid]))
        )


def test_option_abbreviations_are_rejected():
    with pytest.raises(ValueError):
        parse_tokens(["requests", "--lim", "2"])


async def test_invalid_raw_fixture_is_diagnostic(make_runtime):
    runtime = make_runtime(
        {"rules": [{"id": "r", "match": {}, "response": {"raw": {"choices": []}}}]}
    )
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload(stream=True))
    assert response.status_code == 400
    assert "raw fixture" in response.json()["error"]["message"]


async def test_raw_fixture_tools_obey_choice_and_schema(make_runtime):
    body = {
        "id": "fixed",
        "created": 0,
        "model": "fake",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "fixed_call",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"file_path":"README.md"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    runtime = make_runtime({"rules": [{"id": "r", "match": {}, "response": {"raw": body}}]})
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload("anything", [READ]))
        assert response.json() == body
        response = await client.post(
            "/v1/chat/completions", json=payload("anything", [READ], stream=True)
        )
        assert response.content.endswith(b"data: [DONE]\n\n")
        response = await client.post(
            "/v1/chat/completions", json=payload("anything", [READ], tool_choice="none")
        )
        assert response.status_code == 400


async def test_errored_generation_does_not_commit_state(make_runtime):
    runtime = make_runtime(
        {"rules": [{"id": "r", "match": {}, "responses": [{"template": "${missing}"}, "next"]}]}
    )
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload())
    assert response.status_code == 400
    assert not runtime.journal.rows("SELECT * FROM sessions")


async def test_restart_expires_pending_controls(tmp_path):
    path = str(tmp_path / "controls.sqlite3")
    journal = Journal(path)
    runtime = Runtime(Config(), journal)
    result = await runtime.control.dispatch(["override", "next", '{"content":"stale"}'])
    journal.close()
    journal = Journal(path)
    try:
        runtime = Runtime(Config(), journal)
        assert not runtime.control.pending
        assert (
            journal.rows("SELECT status FROM controls WHERE id=?", (result["control"],))[0][
                "status"
            ]
            == "expired"
        )
    finally:
        journal.close()


def test_fixture_newlines_and_config_formats(tmp_path):
    (tmp_path / "fixture.txt").write_bytes(b"preserve\r\nnewlines\r\n")
    data = {"rules": [{"id": "r", "response": {"fixture": "fixture.txt"}}]}
    for suffix, text in (
        ("json", json.dumps(data)),
        ("yaml", "rules:\n  - id: r\n    response:\n      fixture: fixture.txt\n"),
    ):
        path = tmp_path / ("sim." + suffix)
        path.write_text(text)
        assert Config.load(path).rules[0]["response"]["content"] == "preserve\r\nnewlines\r\n"


def test_fixture_cycle_and_invalid_config_root(tmp_path):
    (tmp_path / "recursive.json").write_text('{"fixture":"recursive.json"}')
    with pytest.raises(ValueError, match="Cyclic"):
        Config.from_dict(
            {"rules": [{"id": "r", "response": {"fixture": "recursive.json"}}]}, tmp_path
        )
    path = tmp_path / "bad.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="object"):
        Config.load(path)


async def test_sequence_tool_response_fixture_tracks_pending_ids(make_runtime):
    runtime = make_runtime(
        {
            "rules": [{"id": "r", "sequence": "s"}],
            "sequences": {
                "s": {
                    "steps": [
                        {
                            "response": {
                                "tool": {"intent": "read", "arguments": {"path": "README.md"}}
                            }
                        },
                        {"response": {"template": "Returned ${tool_result}"}},
                    ]
                }
            },
        }
    )
    request = payload("inspect", [READ])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        tool_result(request, first, "Literal $HOME in documentation")
        second = assistant(await client.post("/v1/chat/completions", json=request))
    assert second["content"] == "Returned Literal $HOME in documentation"


async def test_empty_statistics_and_exact_binary_compare(make_runtime):
    runtime = make_runtime()
    async with control_client(runtime) as control:
        stats = await command(control, "stats")
        assert stats["total"] == stats["incomplete"] == stats["errors"] == 0
        for byte in (b"\x80", b"\xff"):
            iid = runtime.journal.capture("binary", "POST", "/test", [], b"{}")
            runtime.journal.complete(iid, 200, [], byte, {})
        compared = await command(control, "compare", "1", "2", "--exact")
        assert not compared["response_equal"]
        assert compared["diff"]
