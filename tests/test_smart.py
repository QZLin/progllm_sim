import json

import pytest

from conftest import READ, SHELL, api_client, assistant, payload, tool
from progllm_sim.smart import convert, recognize


@pytest.mark.parametrize(
    "text,intent",
    [
        ("briefly explore this project", "explore"),
        ("list the directory", "list"),
        ("read README.md", "read"),
        ('search for "TODO"', "search"),
        ("run pytest -q", "run"),
        ('write "file.txt" "hello"', "write"),
        ("探索这个项目", "explore"),
        ("something unrelated", None),
    ],
)
def test_intents(text, intent):
    decision = recognize(text)
    assert decision["intent"] == intent
    assert 0 <= decision["confidence"] <= 1
    assert decision == recognize(text)


async def test_alias_and_schema_type_conversion(make_runtime):
    execute = tool(
        "exec_command",
        {
            "command": {"type": "string"},
            "count": {"type": "integer"},
            "timeout": {"type": "number"},
            "enabled": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "integer"}},
            "options": {"type": "object", "properties": {"retries": {"type": "integer"}}},
            "mode": {"enum": ["fast", "slow"], "default": "fast"},
        },
        ["command", "count", "enabled"],
    )
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post(
                "/v1/chat/completions",
                json=payload(
                    'run cmd="pytest -q" count=3 timeout=2.5 enabled=yes tags=[1,2] options={"retries":"4"}',
                    [execute],
                ),
            )
        )
    args = json.loads(message["tool_calls"][0]["function"]["arguments"])
    assert args == {
        "command": "pytest -q",
        "count": 3,
        "timeout": 2.5,
        "enabled": True,
        "tags": [1, 2],
        "options": {"retries": 4},
        "mode": "fast",
    }


@pytest.mark.parametrize(
    "schema,value,expected",
    [
        ({"type": ["integer", "null"]}, "4", 4),
        ({"type": ["integer", "null"]}, "null", None),
        ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, "3", 3),
        ({"type": "array", "items": {"type": "boolean"}}, "true,false", [True, False]),
        ({"type": "integer"}, "2.7", "2.7"),
        ({"type": "number"}, "nan", "nan"),
    ],
)
def test_conversion(schema, value, expected):
    assert convert(value, schema) == expected


async def test_local_schema_refs(make_runtime):
    execute = tool(
        "exec_command",
        {"cmd": {"type": "string"}, "count": {"$ref": "#/$defs/count"}},
        ["cmd", "count"],
        **{"$defs": {"count": {"type": "integer", "minimum": 1}}},
    )
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post(
                "/v1/chat/completions", json=payload('run cmd="ls" count=2', [execute])
            )
        )
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["count"] == 2


async def test_ambiguous_tools_do_not_guess(make_runtime):
    runtime = make_runtime()
    tools = [
        tool("read_a", {"path": {"type": "string"}}, ["path"]),
        tool("read_b", {"path": {"type": "string"}}, ["path"]),
    ]
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload("read README.md", tools))
        message = assistant(response)
    assert "tool_calls" not in message
    assert "ambiguous_tools" in message["content"]
    decision = json.loads(
        runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))["decision"]
    )
    assert decision["tool"]["confidence"] == 0
    assert len(decision["tool"]["candidates"]) == 2


async def test_missing_arguments_and_invalid_values(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post("/v1/chat/completions", json=payload("read a file", [READ]))
        )
        assert "tool_calls" not in message
        assert "required property" in message["content"]
        execute = tool(
            "exec_command",
            {"cmd": {"type": "string"}, "count": {"type": "integer", "minimum": 1}},
            ["cmd", "count"],
        )
        message = assistant(
            await client.post(
                "/v1/chat/completions", json=payload("run pytest count=wrong", [execute])
            )
        )
        assert "tool_calls" not in message
        assert "integer" in message["content"]


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "INVALID"},
        {"properties": []},
        {"$ref": "https://example.invalid/schema"},
        {"$ref": "#/missing"},
    ],
)
async def test_invalid_schema_safe_without_network(make_runtime, schema, monkeypatch):
    import urllib.request

    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime attempted a network request")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    runtime = make_runtime()
    broken = tool("exec_command", **schema)
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload("run pytest", [broken]))
    message = assistant(response)
    assert "tool_calls" not in message
    decision = json.loads(
        runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))["decision"]
    )
    assert (
        decision["tool"].get("rejected")
        or decision["tool"].get("reason") == "invalid_schema_reference"
    )


async def test_duplicate_tools_are_rejected(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post("/v1/chat/completions", json=payload("read README.md", [READ, READ]))
        )
    assert "tool_calls" not in message


async def test_shell_fallback_quotes_paths(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post(
                "/v1/chat/completions",
                json=payload("list directory path='a; rm -rf nope'", [SHELL]),
            )
        )
    args = json.loads(message["tool_calls"][0]["function"]["arguments"])
    assert args["cmd"] == "ls -la -- 'a; rm -rf nope'"


async def test_explicit_tool_resolves_ambiguity(make_runtime):
    runtime = make_runtime()
    tools = [
        tool("read_a", {"path": {"type": "string"}}, ["path"]),
        tool("read_b", {"path": {"type": "string"}}, ["path"]),
    ]
    async with api_client(runtime) as client:
        message = assistant(
            await client.post(
                "/v1/chat/completions", json=payload("read README.md with read_b", tools)
            )
        )
    assert message["tool_calls"][0]["function"]["name"] == "read_b"


async def test_json_object_arguments_and_write_missing_content(make_runtime):
    runtime = make_runtime()
    write = tool(
        "write_file",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    )
    async with api_client(runtime) as client:
        message = assistant(
            await client.post(
                "/v1/chat/completions",
                json=payload('write {"file_path":"note.txt","text":"hello"}', [write]),
            )
        )
        assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
            "path": "note.txt",
            "content": "hello",
        }
        message = assistant(
            await client.post("/v1/chat/completions", json=payload("write note.txt", [write]))
        )
        assert "tool_calls" not in message


async def test_unrelated_path_tool_is_not_used_for_listing(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(
            await client.post("/v1/chat/completions", json=payload("list directory", [READ]))
        )
    assert "tool_calls" not in message
