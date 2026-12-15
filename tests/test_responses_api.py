import asyncio
import base64
import json

import pytest

from conftest import LIST, READ, api_client, command, control_client, tool
from progllm_sim.config import Config
from progllm_sim.journal import Journal
from progllm_sim.runtime import Runtime
from test_files import upload


def response_request(text="hello", tools=None, **kwargs):
    result = {"model": "fake", "input": text, **kwargs}
    if tools is not None:
        result["tools"] = [{"type": "function", **t["function"]} for t in tools]
    return result


def output_text(body):
    return "".join(
        part["text"]
        for item in body["output"]
        if item["type"] == "message"
        for part in item["content"]
    )


def sse_events(response):
    result = []
    for frame in response.text.strip().split("\n\n"):
        event, data = frame.split("\n", 1)
        value = json.loads(data.removeprefix("data: "))
        assert event == "event: " + value["type"]
        result.append(value)
    return result


@pytest.mark.smoke
async def test_responses_create_retrieve_delete_and_raw_capture(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    raw = b'{ "model":"fake", "input":"hello \\u4e16\\u754c", "metadata":{"case":"raw"} }\n'
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/responses", content=raw, headers={"x-simulator-session": "response-raw"}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["object"] == "response" and body["status"] == "completed"
        assert output_text(body) == "hello 世界"
        assert body["metadata"] == {"case": "raw"}
        assert (
            body["usage"]["total_tokens"]
            == body["usage"]["input_tokens"] + body["usage"]["output_tokens"]
        )
        row = runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))
        assert row["request_body"] == raw and row["response_body"] == response.content
        assert json.loads(row["decision"])["protocol"] == "responses"
        assert (await client.get("/v1/responses/" + body["id"])).json() == body
        inputs = (await client.get(f"/v1/responses/{body['id']}/input_items")).json()
        assert inputs["data"][0]["content"] == [{"type": "input_text", "text": "hello 世界"}]
        assert (await client.delete("/v1/responses/" + body["id"])).json()["deleted"] is True
        assert (await client.get("/v1/responses/" + body["id"])).status_code == 404


async def test_responses_stream_text_and_retrieval_stream(make_runtime):
    runtime = make_runtime({"mode": "echo", "stream_chunk_size": 2})
    async with api_client(runtime) as client:
        response = await client.post("/v1/responses", json=response_request("a世界bc", stream=True))
        assert response.status_code == 200, response.text
        events = sse_events(response)
        assert [e["sequence_number"] for e in events] == list(range(len(events)))
        assert (
            events[0]["type"] == "response.created" and events[1]["type"] == "response.in_progress"
        )
        assert events[-1]["type"] == "response.completed"
        assert (
            events[0]["response"]["status"] == "in_progress"
            and events[0]["response"]["usage"] is None
        )
        assert (
            "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
            == "a世界bc"
        )
        body = events[-1]["response"]
        assert body["status"] == "completed" and output_text(body) == "a世界bc"
        assert "[DONE]" not in response.text
        assert (await client.get("/v1/responses/" + body["id"])).json() == body
        replayed = await client.get("/v1/responses/" + body["id"], params={"stream": "true"})
        assert sse_events(replayed)[-1]["response"] == body
    assert (
        runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))[
            "response_body"
        ]
        == response.content
    )


async def test_responses_function_stream_and_previous_tool_output(make_runtime):
    runtime = make_runtime({"stream_chunk_size": 3})
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/responses", json=response_request("read src/main.py", [READ], stream=True)
        )
        assert response.status_code == 200, response.text
        events = sse_events(response)
        body = events[-1]["response"]
        call = body["output"][0]
        assert call["type"] == "function_call" and call["name"] == "read_file"
        assert json.loads(call["arguments"]) == {"file_path": "src/main.py"}
        assert (
            "".join(
                e["delta"] for e in events if e["type"] == "response.function_call_arguments.delta"
            )
            == call["arguments"]
        )
        request = response_request(
            [
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": "REAL TOOL RESULT",
                }
            ],
            [READ],
            previous_response_id=body["id"],
        )
        result = await client.post("/v1/responses", json=request)
        assert result.status_code == 200, result.text
        assert "REAL TOOL RESULT" in output_text(result.json())
        assert result.headers["x-simulator-session"] == response.headers["x-simulator-session"]
        assert runtime.journal.state(result.headers["x-simulator-session"])["turn"] == 2


async def test_responses_multi_turn_exploration(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        first = (
            await client.post(
                "/v1/responses", json=response_request("briefly explore this project", [LIST, READ])
            )
        ).json()
        first_call = first["output"][0]
        assert first_call["name"] == "list_directory"
        second_response = await client.post(
            "/v1/responses",
            json=response_request(
                [
                    {
                        "type": "function_call_output",
                        "call_id": first_call["call_id"],
                        "output": '["docs/README.md","src"]',
                    }
                ],
                [LIST, READ],
                previous_response_id=first["id"],
            ),
        )
        assert second_response.status_code == 200, second_response.text
        second = second_response.json()
        second_call = second["output"][0]
        assert second_call["name"] == "read_file"
        assert json.loads(second_call["arguments"]) == {"file_path": "docs/README.md"}
        third_response = await client.post(
            "/v1/responses",
            json=response_request(
                [
                    {
                        "type": "function_call_output",
                        "call_id": second_call["call_id"],
                        "output": "# A real project description",
                    }
                ],
                [LIST, READ],
                previous_response_id=second["id"],
            ),
        )
        assert third_response.status_code == 200, third_response.text
        assert "real project description" in output_text(third_response.json())


async def test_instructions_not_inherited_and_response_store_false(make_runtime):
    runtime = make_runtime(
        {
            "mode": "fixture",
            "rules": [
                {
                    "id": "instruction",
                    "match": {"scope": "conversation", "contains": "Only once."},
                    "response": "first",
                },
                {"id": "next", "match": {"exact": "next"}, "response": "second"},
            ],
        }
    )
    async with api_client(runtime) as client:
        first = (
            await client.post(
                "/v1/responses", json=response_request("start", instructions="Only once.")
            )
        ).json()
        assert output_text(first) == "first"
        second = await client.post(
            "/v1/responses",
            json=response_request("next", previous_response_id=first["id"], store=False),
        )
        assert second.status_code == 200, second.text
        assert output_text(second.json()) == "second" and second.json()["instructions"] is None
        assert (await client.get("/v1/responses/" + second.json()["id"])).status_code == 404
        assert (
            runtime.journal.interaction(int(second.headers["x-simulator-request-id"]))[
                "response_body"
            ]
            == second.content
        )


async def test_text_file_attachments_and_inline_base64(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as client:
        file = await upload(client, data=b"attachment\r\noriginal")
        request = response_request(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "read this"},
                        {"type": "input_file", "file_id": file["id"]},
                    ],
                }
            ]
        )
        response = await client.post("/v1/responses", json=request)
        assert response.status_code == 200, response.text
        assert output_text(response.json()) == "read this\nattachment\r\noriginal"
        data = base64.b64encode("inline 世界".encode()).decode()
        response = await client.post(
            "/v1/responses",
            json=response_request(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_file", "file_data": "data:text/plain;base64," + data}
                        ],
                    }
                ]
            ),
        )
        assert output_text(response.json()) == "inline 世界"


async def test_input_item_references_and_pagination(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as client:
        first = (
            await client.post(
                "/v1/responses",
                json=response_request([{"role": "user", "content": str(i)} for i in range(3)]),
            )
        ).json()
        query = f"/v1/responses/{first['id']}/input_items"
        items = (await client.get(query, params={"order": "asc"})).json()["data"]
        a = (await client.get(query, params={"limit": 1, "order": "asc"})).json()
        assert a["has_more"] and a["data"] == [items[0]]
        b = (
            await client.get(query, params={"limit": 1, "order": "asc", "after": a["last_id"]})
        ).json()
        assert b["data"] == [items[1]]
        response = await client.post(
            "/v1/responses",
            json=response_request([{"type": "item_reference", "id": items[0]["id"]}]),
        )
        assert output_text(response.json()) == "0"
        assert (await client.get(query, params={"after": "missing"})).status_code == 400


@pytest.mark.parametrize(
    "changes",
    [
        {"model": None},
        {"input": None},
        {"input": ["bad"]},
        {"input": [{"role": [], "content": "bad"}]},
        {"input": [{"type": "unknown"}]},
        {"input": [{"type": "function_call", "call_id": "x", "name": "x", "arguments": "bad"}]},
        {"input": [{"type": "function_call_output", "output": "bad"}]},
        {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_file", "file_url": "https://example.invalid/x"}],
                }
            ]
        },
        {"background": True},
        {"stream": "yes"},
        {"store": "false"},
        {"metadata": []},
        {"max_output_tokens": 0},
        {"tool_choice": {"type": "function"}},
        {"tools": [{"type": "code_interpreter"}]},
        {"text": {"format": {"type": "json_schema"}}},
        {"stream_options": "invalid"},
        {"stream_options": {"include_obfuscation": "yes"}},
        {"temperature": -1},
        {"top_p": 2},
        {"truncation": []},
        {"reasoning": "invalid"},
        {
            "input": [
                {"type": "function_call", "call_id": "x", "name": "x", "arguments": '{"value":NaN}'}
            ]
        },
    ],
)
async def test_invalid_responses_requests(make_runtime, changes):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        response = await client.post("/v1/responses", json={**response_request(), **changes})
    assert response.status_code == 400, response.text
    assert "error" in response.json()
    assert not runtime.journal.rows("SELECT * FROM sessions")


@pytest.mark.parametrize(
    "raw", [b"{bad", b"[]", b"null", b'"text"', b"\xff", b'{"model":"fake","input":NaN}']
)
async def test_invalid_raw_responses_are_captured(make_runtime, raw):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        response = await client.post("/v1/responses", content=raw)
    assert response.status_code == 400
    assert (
        runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))["request_body"]
        == raw
    )


async def test_missing_references_and_binary_attachment(make_runtime):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        assert (
            await client.post(
                "/v1/responses", json=response_request(previous_response_id="missing")
            )
        ).status_code == 404
        assert (await client.get("/v1/responses/missing")).status_code == 404
        assert (
            await client.post(
                "/v1/responses",
                json=response_request([{"type": "item_reference", "id": "missing"}]),
            )
        ).status_code == 404
        assert (
            await client.post(
                "/v1/responses",
                json=response_request(
                    [{"role": "user", "content": [{"type": "input_file", "file_id": "missing"}]}]
                ),
            )
        ).status_code == 404
        file = await upload(client, data=b"\xff")
        assert (
            await client.post(
                "/v1/responses",
                json=response_request(
                    [{"role": "user", "content": [{"type": "input_file", "file_id": file["id"]}]}]
                ),
            )
        ).status_code == 400


async def test_named_tool_choice_no_execution_and_null_parameters(make_runtime, tmp_path):
    runtime = make_runtime()
    custom = tool("calculate", {"value": {"type": "integer"}}, ["value"])
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/responses",
            json=response_request(
                "value=4", [custom], tool_choice={"type": "function", "name": "calculate"}
            ),
        )
        assert response.status_code == 200, response.text
        assert json.loads(response.json()["output"][0]["arguments"]) == {"value": 4}
        target = tmp_path / "never-executed"
        shell = tool("exec_command", {"cmd": {"type": "string"}}, ["cmd"])
        response = await client.post(
            "/v1/responses", json=response_request(f"run touch {target}", [shell])
        )
        assert response.json()["output"][0]["name"] == "exec_command" and not target.exists()
        response = await client.post(
            "/v1/responses", json=response_request("ping", tools=[tool("ping")])
        )
        assert response.json()["output"][0]["arguments"] == "{}"
        response = await client.post(
            "/v1/responses",
            json={
                "model": "fake",
                "input": "ping",
                "tools": [{"type": "function", "name": "ping", "parameters": None, "strict": None}],
            },
        )
        assert response.json()["output"][0]["arguments"] == "{}"


async def test_response_control_replay_faults_and_context_isolation(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as api, control_client(runtime) as control:
        assert (await control.post("/v1/responses", json=response_request())).status_code == 404
        await command(control, "pause")
        pending = asyncio.create_task(
            api.post("/v1/responses", json=response_request("original", stream=True))
        )
        try:
            for _ in range(100):
                waiting = (await command(control, "stats"))["waiting"]
                if waiting:
                    break
                await asyncio.sleep(0.005)
            assert waiting
            iid = waiting[0]["interaction"]
            await command(control, "override", f"request:{iid}", '{"content":"overridden"}')
            await command(control, "step")
            response = await asyncio.wait_for(pending, 2)
            assert output_text(sse_events(response)[-1]["response"]) == "overridden"
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            await command(control, "resume")
        response = await api.post("/v1/responses", json=response_request("replay me", stream=True))
        iid = response.headers["x-simulator-request-id"]
        replay = await command(control, "replay", iid)
        compared = await command(control, "compare", iid, str(replay["interaction"]))
        assert compared["response_equal"] and compared["request_equal"]
        await command(control, "inject", "next", '{"status":503}')
        response = await api.post("/v1/responses", json=response_request(stream=True))
        assert (
            response.status_code == 503 and response.headers["content-type"] == "application/json"
        )
        await command(control, "inject", "next", '{"truncate":12}')
        response = await api.post("/v1/responses", json=response_request(stream=True))
        assert len(response.content) == 12


async def test_response_storage_survives_restart(tmp_path):
    path = str(tmp_path / "history.sqlite3")
    journal = Journal(path)
    async with api_client(Runtime(Config(mode="echo"), journal)) as client:
        first = (await client.post("/v1/responses", json=response_request("one"))).json()
    journal.close()
    journal = Journal(path)
    try:
        runtime = Runtime(Config(mode="echo"), journal)
        async with api_client(runtime) as client:
            assert (await client.get("/v1/responses/" + first["id"])).json() == first
            response = await client.post(
                "/v1/responses", json=response_request("two", previous_response_id=first["id"])
            )
            assert output_text(response.json()) == "two"
            assert runtime.journal.state(response.headers["x-simulator-session"])["turn"] == 2
    finally:
        journal.close()


async def test_model_catalog_detail_and_unknown_model(make_runtime):
    runtime = make_runtime({"model": "org/model"})
    async with api_client(runtime) as client:
        model = (await client.get("/v1/models")).json()["data"][0]
        assert (await client.get("/v1/models/org%2Fmodel")).json() == model
        response = await client.get("/v1/models/missing")
        assert response.status_code == 404 and "error" in response.json()


async def test_response_incomplete_raw_fixture_and_replay_body_limit(make_runtime):
    raw = {
        "id": "fixed",
        "created": 0,
        "model": "fake",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "partial"},
                "finish_reason": "length",
            }
        ],
    }
    runtime = make_runtime({"rules": [{"id": "raw", "response": {"raw": raw}}]})
    async with api_client(runtime) as client:
        response = await client.post("/v1/responses", json=response_request(stream=True))
        last = sse_events(response)[-1]
        assert last["type"] == "response.incomplete"
        assert last["response"]["incomplete_details"] == {"reason": "max_output_tokens"}
        assert last["response"]["output"][0]["status"] == "incomplete"
    runtime = make_runtime({"max_body_bytes": 1})
    async with api_client(runtime) as client, control_client(runtime) as control:
        response = await client.post("/v1/responses", json=response_request())
        assert response.status_code == 413
        replay = await command(control, "replay", response.headers["x-simulator-request-id"])
        assert replay["status"] == 413


async def test_api_routing_errors_use_openai_json_shape(make_runtime):
    async with api_client(make_runtime()) as client:
        for method, path, status in (
            ("GET", "/v1/responses", 405),
            ("POST", "/v1/models", 405),
            ("GET", "/v1/unknown", 404),
        ):
            response = await client.request(method, path)
            assert response.status_code == status
            assert "error" in response.json()
            if status == 405:
                assert "allow" in response.headers
