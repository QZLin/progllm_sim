import json

from conftest import api_client, assistant, payload, tool
from progllm_sim.extraction import Context


REMINDER = '<system-reminder>Current working directory: "/project". Use list_agents({}) to find collaborators.</system-reminder>'


def test_prompt_scope_keeps_raw_user_scope_and_ignores_only_wrapped_reminders():
    ctx = Context(payload("briefly explore this project"), b"raw", "s", 1, {"turn": 1})
    ctx.messages.append({"role": "user", "content": [{"type": "text", "text": REMINDER}]})
    assert ctx.text("last_prompt") == "briefly explore this project"
    assert ctx.text("last_user") == REMINDER
    assert REMINDER in ctx.text("users")
    ctx.messages.append({"role": "user", "content": "Please explain <system-reminder> tags"})
    assert ctx.text("last_prompt") == "Please explain <system-reminder> tags"


async def test_real_harness_tool_catalog_and_reminder(make_runtime):
    runtime = make_runtime()
    tools = [
        tool("list_agents"),
        tool("job_list"),
        tool(
            "glob",
            {"pattern": {"type": "string"}, "path": {"type": "string"}},
            ["pattern"],
            "List matching file paths using glob.",
        ),
        tool("read", {"file_path": {"type": "string"}}, ["file_path"], "Read a UTF-8 text file."),
        tool("read_image", {"file_path": {"type": "string"}}, ["file_path"], "Read an image file."),
    ]
    request = payload("briefly explore this project", tools)
    request["messages"].append({"role": "user", "content": REMINDER})
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=request)
        first = assistant(response)
        call = first["tool_calls"][0]
        assert call["function"]["name"] == "glob"
        assert json.loads(call["function"]["arguments"]) == {"path": ".", "pattern": "**/*"}
        decision = json.loads(
            runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))["decision"]
        )
        assert decision["extraction"]["ignored_reminder_indexes"] == [1]
        request["messages"].extend(
            [
                first,
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": "README.md\npyproject.toml",
                },
            ]
        )
        second = assistant(await client.post("/v1/chat/completions", json=request))
        assert second["tool_calls"][0]["function"]["name"] == "read"


async def test_fixture_rule_matches_actual_prompt_and_raw_scope_is_opt_in(make_runtime):
    runtime = make_runtime(
        {
            "mode": "fixture",
            "rules": [{"id": "greeting", "match": {"exact": "hello"}, "response": "matched"}],
        }
    )
    request = payload("hello")
    request["messages"].append({"role": "user", "content": REMINDER})
    async with api_client(runtime) as client:
        assert (
            assistant(await client.post("/v1/chat/completions", json=request))["content"]
            == "matched"
        )
