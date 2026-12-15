import copy
import json

import pytest

from conftest import LIST, READ, SHELL, api_client, assistant, payload
from progllm_sim.config import Config
from progllm_sim.journal import Journal
from progllm_sim.runtime import Runtime
from progllm_sim.sequences import failed


def tool_result(request, message, content):
    request["messages"].append(message)
    request["messages"].append(
        {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": content}
    )


@pytest.mark.smoke
async def test_explore_adapts_to_actual_tools_and_results(make_runtime):
    runtime = make_runtime()
    request = payload("briefly explore this project", [LIST, READ])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        assert first["tool_calls"][0]["function"]["name"] == "list_directory"
        assert json.loads(first["tool_calls"][0]["function"]["arguments"]) == {"path": "."}
        tool_result(request, first, '["package.json", "src", "docs/README.md"]')
        second = assistant(await client.post("/v1/chat/completions", json=request))
        assert second["tool_calls"][0]["function"]["name"] == "read_file"
        assert json.loads(second["tool_calls"][0]["function"]["arguments"]) == {
            "file_path": "docs/README.md"
        }
        tool_result(request, second, "# Demo\nA Python project with pytest tests.")
        third = assistant(await client.post("/v1/chat/completions", json=request))
        assert "tool_calls" not in third
        assert "Python project" in third["content"]
        assert (
            runtime.journal.state(runtime.session_id(json.dumps(request).encode()))["sequence"]
            is None
        )


async def test_explore_shell_only(make_runtime):
    runtime = make_runtime()
    request = payload("briefly explore this project", [SHELL])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        assert json.loads(first["tool_calls"][0]["function"]["arguments"]) == {"cmd": "ls -la -- ."}
        tool_result(request, first, "pyproject.toml\nsrc\n")
        second = assistant(await client.post("/v1/chat/completions", json=request))
        assert json.loads(second["tool_calls"][0]["function"]["arguments"]) == {
            "cmd": "cat -- pyproject.toml"
        }


async def test_sequence_waits_for_matching_call_and_does_not_advance(make_runtime):
    runtime = make_runtime()
    request = payload("explore this project", [LIST, READ])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        unrelated = copy.deepcopy(request)
        unrelated["messages"].append(
            {"role": "tool", "tool_call_id": "unrelated", "content": "README.md"}
        )
        second = assistant(await client.post("/v1/chat/completions", json=unrelated))
        assert "Awaiting tool results" in second["content"]
        assert "tool_calls" not in second
        tool_result(request, first, "README.md")
        third = assistant(await client.post("/v1/chat/completions", json=request))
        assert third["tool_calls"][0]["function"]["name"] == "read_file"


@pytest.mark.parametrize(
    "result",
    [
        '{"error":"denied"}',
        '{"exit_code":1}',
        "Permission denied",
        "Traceback: failure",
        "error: failure",
    ],
)
async def test_explore_stops_on_tool_error(make_runtime, result):
    runtime = make_runtime()
    request = payload("explore this project", [LIST, READ])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        tool_result(request, first, result)
        second = assistant(await client.post("/v1/chat/completions", json=request))
    assert "tool_calls" not in second
    assert "tool failed" in second["content"]


async def test_explore_no_manifest(make_runtime):
    runtime = make_runtime()
    request = payload("explore this project", [LIST])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        tool_result(request, first, "src\ntests")
        second = assistant(await client.post("/v1/chat/completions", json=request))
    assert "No documentation or manifest" in second["content"]


@pytest.mark.parametrize("error", [False, True])
async def test_configured_sequence_result_branch_and_templates(make_runtime, error):
    config = {
        "mode": "fixture",
        "rules": [{"id": "r", "match": {"exact": "inspect"}, "sequence": "s"}],
        "sequences": {
            "s": {
                "steps": [
                    {
                        "tool": {"intent": "list", "arguments": {"path": "."}},
                        "next": 1,
                        "on_error": 2,
                    },
                    {"response": {"content": "Success: ${tool_result}"}, "next": 3},
                    {"response": {"content": "Failure: ${tool_result}"}, "next": 3},
                    {"response": "Done"},
                ]
            }
        },
    }
    runtime = make_runtime(config)
    request = payload("inspect", [LIST])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        tool_result(request, first, '{"exit_code":1}' if error else "README.md")
        second = assistant(await client.post("/v1/chat/completions", json=request))
        assert second["content"].startswith("Failure:" if error else "Success:")
        request["messages"].append(second)
        third = assistant(await client.post("/v1/chat/completions", json=request))
        assert third["content"] == "Done"


async def test_state_survives_restart(tmp_path):
    path = str(tmp_path / "durable.sqlite3")
    journal = Journal(path)
    runtime = Runtime(Config(), journal)
    request = payload("explore this project", [LIST, READ])
    async with api_client(runtime) as client:
        first = assistant(
            await client.post(
                "/v1/chat/completions", json=request, headers={"x-simulator-session": "durable"}
            )
        )
    journal.close()
    journal = Journal(path)
    try:
        runtime = Runtime(Config(), journal)
        tool_result(request, first, "README.md")
        async with api_client(runtime) as client:
            second = assistant(
                await client.post(
                    "/v1/chat/completions", json=request, headers={"x-simulator-session": "durable"}
                )
            )
        assert second["tool_calls"][0]["function"]["name"] == "read_file"
        assert journal.state("durable")["turn"] == 2
    finally:
        journal.close()


def test_failure_detection_success():
    assert not failed('{"exit_code":0,"success":true}')
    assert not failed("No errors found")
