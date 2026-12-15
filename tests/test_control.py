import asyncio
import time

import pytest

from conftest import api_client, assistant, command, control_client, payload
from progllm_sim.control import parse_line, parse_tokens


async def wait_for_waiting(runtime, count):
    async def wait():
        while len(runtime.control.waiting) < count:
            await asyncio.sleep(0.001)

    await asyncio.wait_for(wait(), 2)


@pytest.mark.smoke
async def test_pause_step_resume_and_targeted_override(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as api, control_client(runtime) as control:
        await command(control, "pause")
        first = asyncio.create_task(api.post("/v1/chat/completions", json=payload("first")))
        second = asyncio.create_task(api.post("/v1/chat/completions", json=payload("second")))
        try:
            await wait_for_waiting(runtime, 2)
            stats = await command(control, "stats")
            assert len(stats["waiting"]) == 2
            requests = await command(control, "requests")
            assert all(r["status"] is None for r in requests)
            first_id = runtime.control.waiting[0][0]
            op = await command(
                control, "override", f"request:{first_id}", '{"content":"intervened"}'
            )
            await command(control, "step", "1")
            response = await asyncio.wait_for(first, 2)
            assert assistant(response)["content"] == "intervened"
            assert not second.done()
            matches = await command(control, "matches", str(first_id))
            assert matches["source"] == "override"
            assert matches["controls"] == [op["control"]]
            controls = await command(control, "controls")
            assert next(c for c in controls if c["id"] == op["control"])["status"] == "applied"
            await command(control, "resume")
            assert assistant(await asyncio.wait_for(second, 2))["content"] == "second"
        finally:
            first.cancel()
            second.cancel()
            await asyncio.gather(first, second, return_exceptions=True)


async def test_session_override_force_and_cancel(make_runtime):
    runtime = make_runtime(
        {"rules": [{"id": "forced", "match": {"exact": "NEVER"}, "response": "forced response"}]}
    )
    async with api_client(runtime) as api, control_client(runtime) as control:
        await command(control, "override", "session:target", '{"content":"targeted"}')
        response = await api.post(
            "/v1/chat/completions", json=payload(), headers={"x-simulator-session": "other"}
        )
        assert assistant(response)["content"] != "targeted"
        response = await api.post(
            "/v1/chat/completions", json=payload(), headers={"x-simulator-session": "target"}
        )
        assert assistant(response)["content"] == "targeted"
        await command(control, "force", "next", "forced")
        response = await api.post("/v1/chat/completions", json=payload())
        assert assistant(response)["content"] == "forced response"
        pending = await command(control, "override", "next", '{"content":"cancelled"}')
        await command(control, "cancel", str(pending["control"]))
        response = await api.post("/v1/chat/completions", json=payload())
        assert assistant(response)["content"] != "cancelled"


async def test_inject_errors_delays_truncation_and_malformed(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as api, control_client(runtime) as control:
        await command(control, "inject", "next", '{"status":503,"message":"unavailable"}')
        response = await api.post("/v1/chat/completions", json=payload(stream=True))
        assert response.status_code == 503
        assert response.json()["error"]["message"] == "unavailable"
        await command(control, "inject", "next", '{"delay":0.02}')
        start = time.monotonic()
        assert assistant(await api.post("/v1/chat/completions", json=payload()))
        assert time.monotonic() - start >= 0.02
        await command(control, "inject", "next", '{"truncate":10}')
        response = await api.post("/v1/chat/completions", json=payload(stream=True))
        assert len(response.content) == 10
        assert b"[DONE]" not in response.content
        await command(control, "inject", "next", '{"malformed":true}')
        response = await api.post("/v1/chat/completions", json=payload())
        assert response.content == b"{invalid"


async def test_replay_compare_inspection_and_context_independence(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as api, control_client(runtime) as control:
        response = await api.post(
            "/v1/chat/completions",
            json=payload("hello"),
            headers={"x-simulator-session": "original"},
        )
        iid = response.headers["x-simulator-request-id"]
        before = runtime.journal.state("original")
        for arguments in (
            ("request", iid),
            ("response", iid),
            ("trace", iid),
            ("matches", iid),
            ("requests", "--session", "original"),
            ("sessions",),
            ("session", "original"),
            ("rules",),
            ("sequences",),
            ("sequence", "@explore"),
            ("config",),
            ("stats",),
        ):
            await command(control, *arguments)
        assert runtime.journal.state("original") == before
        assert len(runtime.journal.rows("SELECT * FROM interactions")) == 1
        replay = await command(control, "replay", iid)
        compared = await command(control, "compare", iid, str(replay["interaction"]))
        assert compared["request_equal"]
        assert compared["response_equal"]
        assert not compared["raw_response_equal"]
        assert replay["session"] != "original"
        assert runtime.journal.state("original") == before
        exact = await command(control, "compare", iid, str(replay["interaction"]), "--exact")
        assert not exact["response_equal"]


@pytest.mark.parametrize(
    "tokens",
    [
        ["Pause"],
        ["please", "pause"],
        ["step", "0"],
        ["step", "-1"],
        ["requests", "--limit", "nope"],
        ["request", "1", "extra"],
        ["override", "next"],
        ["quit"],
    ],
)
def test_repl_parser_has_no_fuzzy_matching(tokens):
    with pytest.raises(ValueError):
        parse_tokens(tokens)


def test_repl_json_quoting_and_validation():
    line = 'override next \'{"content":"precise reply"}\''
    tokens = parse_line(line)
    assert tokens == ["override", "next", '{"content":"precise reply"}']
    assert parse_tokens(tokens)["value"] == '{"content":"precise reply"}'
    with pytest.raises(ValueError):
        parse_line("override next 'broken")


@pytest.mark.parametrize(
    "tokens",
    [
        ["step"],
        ["force", "next", "missing"],
        ["override", "whatever", "{}"],
        ["inject", "next", '{"status":200}'],
        ["inject", "next", '{"delay":-1}'],
        ["inject", "next", '{"malformed":"yes"}'],
        ["inject", "next", '{"unknown":1}'],
        ["override", "next", '{"fixture":"/etc/passwd"}'],
        ["request", "999"],
        ["session", "missing"],
        ["sequence", "missing"],
    ],
)
async def test_invalid_operations_rejected_audited(make_runtime, tokens):
    runtime = make_runtime()
    async with control_client(runtime) as control:
        response = await control.post("/commands", json={"arguments": tokens})
    assert response.status_code == 400
    assert not runtime.control.pending
    assert runtime.journal.rows("SELECT * FROM events WHERE kind='control.rejected'")


async def test_control_auth_and_interface_isolation(make_runtime):
    runtime = make_runtime()
    async with control_client(runtime, "secret") as client:
        assert (await client.post("/commands", json={"arguments": ["pause"]})).status_code == 401
        response = await client.post(
            "/commands", json={"arguments": ["stats"]}, headers={"authorization": "Bearer secret"}
        )
        assert response.status_code == 200
        assert (await client.post("/v1/chat/completions", json=payload())).status_code == 404
        response = await client.post(
            "/commands",
            json={"arguments": ["pause"], "messages": []},
            headers={"authorization": "Bearer secret"},
        )
        assert response.status_code == 400
    assert not runtime.control.paused
    assert not runtime.journal.rows("SELECT * FROM interactions")


async def test_step_permits_queue_in_order_and_cancellation(make_runtime):
    runtime = make_runtime({"mode": "echo"})
    async with api_client(runtime) as api, control_client(runtime) as control:
        await command(control, "pause")
        tasks = [
            asyncio.create_task(api.post("/v1/chat/completions", json=payload(str(i))))
            for i in range(3)
        ]
        try:
            await wait_for_waiting(runtime, 3)
            tasks[0].cancel()
            await asyncio.gather(tasks[0], return_exceptions=True)
            await command(control, "step", "2")
            responses = await asyncio.wait_for(asyncio.gather(*tasks[1:]), 2)
            assert [assistant(r)["content"] for r in responses] == ["1", "2"]
            assert runtime.control.permits == 0
            assert runtime.control.waiting == []
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
