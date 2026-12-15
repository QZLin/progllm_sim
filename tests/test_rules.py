import json

import pytest

from conftest import api_client, assistant, payload
from progllm_sim.config import Config
from progllm_sim.extraction import Context
from progllm_sim.matching import Similarity


@pytest.mark.smoke
async def test_priority_conditions_and_all_rule_scores(make_runtime):
    runtime = make_runtime(
        {
            "rules": [
                {"id": "low", "priority": 0, "match": {"contains": "project"}, "response": "low"},
                {
                    "id": "high",
                    "priority": 10,
                    "match": {"contains": ["project", "status"], "tokens": ["status"]},
                    "conditions": {"turn": 1, "roles": ["user"], "min_messages": 1},
                    "response": {"template": "${session}/${turn}/${text}"},
                },
                {
                    "id": "fuzzy",
                    "priority": -1,
                    "match": {"fuzzy": "what is the project status", "threshold": 0.4},
                    "response": "fuzzy",
                },
            ]
        }
    )
    async with api_client(runtime) as client:
        response = await client.post(
            "/v1/chat/completions",
            json=payload("project status"),
            headers={"x-simulator-session": "rules"},
        )
        assert assistant(response)["content"] == "rules/1/project status"
        row = runtime.journal.interaction(int(response.headers["x-simulator-request-id"]))
        decision = json.loads(row["decision"])
        assert decision["selected_rule"] == "high"
        assert len(decision["rules"]) == 3
        assert decision["rules"][-1]["scores"]["ngram_tfidf"] > 0
        response = await client.post(
            "/v1/chat/completions",
            json=payload("project status"),
            headers={"x-simulator-session": "rules"},
        )
        assert assistant(response)["content"] == "low"


@pytest.mark.parametrize(
    "scope,text",
    [
        ("last_user", "last"),
        ("last_message", "result"),
        ("users", "first\nlast"),
        ("conversation", "sys\nfirst\nlast\nresult"),
        ("tool_results", "result"),
        ("raw", "ORIGINAL"),
    ],
)
def test_scopes_preserve_order(scope, text):
    ctx = Context(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "first"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "last"},
                        {"type": "image_url", "image_url": {"url": "data:..."}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call1", "content": "result"},
            ]
        },
        b"ORIGINAL",
        "s",
        1,
        {"turn": 1},
    )
    assert ctx.text(scope) == text


@pytest.mark.parametrize(
    "mode,expected,status",
    [
        ("hybrid", "rule", 200),
        ("smart", "fallback", 200),
        ("fixture", "rule", 200),
        ("echo", "hello", 200),
    ],
)
async def test_modes(make_runtime, mode, expected, status):
    runtime = make_runtime(
        {
            "mode": mode,
            "fallback": "fallback",
            "rules": [{"id": "r", "match": {}, "response": "rule"}],
        }
    )
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload("hello"))
    assert response.status_code == status
    assert assistant(response)["content"] == expected


async def test_fixture_miss_stream_is_http_error(make_runtime):
    runtime = make_runtime({"mode": "fixture"})
    async with api_client(runtime) as client:
        response = await client.post("/v1/chat/completions", json=payload(stream=True))
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["type"] == "fixture_miss"


@pytest.mark.parametrize(
    "repeat,expected",
    [("last", ["a", "b", "b"]), ("cycle", ["a", "b", "a"]), ("error", ["a", "b", 409])],
)
async def test_response_sequences(make_runtime, repeat, expected):
    runtime = make_runtime(
        {"rules": [{"id": "r", "match": {}, "responses": ["a", "b"], "repeat": repeat}]}
    )
    async with api_client(runtime) as client:
        for result in expected:
            response = await client.post("/v1/chat/completions", json=payload())
            assert (
                response.status_code == result
                if isinstance(result, int)
                else assistant(response)["content"] == result
            )


def test_similarity_deterministic():
    engine = Similarity(["explore this project", "read a file"])
    assert engine.score("explore this project", "explore this project")["combined"] == 1
    assert engine.score("briefly explore this project", "explore this project")["combined"] > 0.6
    assert engine.score("bananas", "explore this project")["combined"] < 0.3
    assert engine.score("x", "y") == engine.score("x", "y")


def test_fixture_loading_and_toml(tmp_path):
    (tmp_path / "reply.txt").write_bytes(b"exact fixture\n")
    path = tmp_path / "sim.toml"
    path.write_text(
        'mode="fixture"\n[[rules]]\nid="fixture"\n[rules.match]\nexact="x"\n[rules.response]\nfixture="reply.txt"\n'
    )
    config = Config.load(path)
    assert config.rules[0]["response"] == {"content": "exact fixture\n"}
    assert Config.load("examples/simulator.toml").sequences["inspect"]


@pytest.mark.parametrize(
    "data",
    [
        {"mode": "bad"},
        {"unknown": 1},
        {"stream_chunk_size": 0},
        {"rules": [{"id": "r", "response": "a", "match": {"scope": "bad"}}]},
        {"rules": [{"id": "r", "response": "a", "match": {"regex": "["}}]},
        {"rules": [{"id": "r", "responses": []}]},
        {"rules": [{"id": "r", "sequence": "missing"}]},
        {"sequences": {"s": {"steps": [{"response": "x", "next": 10}]}}},
    ],
)
def test_invalid_config(data):
    with pytest.raises((ValueError, __import__("re").error)):
        Config.from_dict(data)
