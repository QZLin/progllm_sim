# Programmable LLM Simulator

A local, programmable OpenAI-compatible upstream service for testing Code Agents. It generates assistant messages and tool calls without an LLM, model download, GPU, or local execution of agent tools. Python 3.11+, managed and packaged with `uv`.

The LLM API and developer control REPL have separate ports, parsers, and interaction contexts. The REPL accepts explicit commands only. API requests continue normally when no REPL is connected.

## Start

```bash
# Install uv first if needed: python -m pip install uv
uv sync --locked
uv run progllm-sim validate examples/simulator.toml
uv run progllm-sim serve --config examples/simulator.toml --db simulator.sqlite3
```

The API listens on `http://127.0.0.1:8000`, the control interface on `http://127.0.0.1:8001`. Configure an OpenAI Chat Completions client with base URL `http://127.0.0.1:8000/v1` and any dummy API key. Any requested model name is accepted; `/v1/models` lists the configured model.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Simulator-Session: my-test' \
  -d '{"model":"progllm-sim","messages":[{"role":"user","content":"hello simulator"}]}'

# An exploration request using schemas supplied by the agent:
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Simulator-Session: exploration' \
  --data-binary @examples/explore_request.json

# Complete the exploration loop using fixed, simulated agent tool results:
uv run python examples/explore_client.py
```

Add `"stream": true` to request SSE. Streaming includes role/content deltas, indexed tool calls with argument deltas, finish reasons, optional `stream_options.include_usage`, and `[DONE]`. HTTP errors are returned as JSON with an `error` object. `tool_choice` (`auto`, `none`, `required`, named function) and `parallel_tool_calls=false` are respected. Only `n=1` is supported. Sampling/token-limit fields are accepted but do not invoke sampling or truncate configured replies. Usage counts are deterministic character-based approximations.

## Program responses with TOML

[examples/simulator.toml](examples/simulator.toml) is a working configuration with text/JSON fixtures, a fuzzy rule, a cycling response list, and a branched action sequence. TOML is preferred; JSON and YAML are also supported. Fixtures resolve relative to the configuration file and are loaded during validation/startup.

```toml
mode = "hybrid"
stream_chunk_size = 16

[[rules]]
id = "project-status"
priority = 100
[rules.match]
scope = "last_user"
contains = ["project", "status"]
[rules.response]
template = "Session ${session}, turn ${turn}: ready."

[[rules]]
id = "read-docs"
priority = 50
[rules.match]
exact = "read the documentation"
[rules.response.tool]
intent = "read"
arguments = { path = "README.md" }
```

| Mode | Behavior |
| --- | --- |
| `hybrid` | Explicit rules first; smart intent/tool generation when no rule matches. |
| `smart` | Smart intent/tool generation; rules remain inspectable and explicitly forceable. |
| `fixture` | Configured rules and their sequences only; unmatched requests return HTTP 422. |
| `echo` | Echo the extracted last user message. |

All rule match fields and conditions are combined with AND. Higher priority wins; ties follow configuration order. Matching scopes include last user/message, all users, full conversation, tool results, and raw request body. Rules support exact text, substrings, regex, token inclusion, intent, and fuzzy similarity. Every rule's checks and component scores are recorded, including losing rules.

Smart mode recognizes a small explicit vocabulary for exploration, listing, reading, searching, running commands, and writing. It ranks the tools supplied in the request, resolves parameter aliases, extracts explicit JSON/key=value arguments and simple paths, converts values according to JSON Schema, and validates the result. Equal top-ranked tools and invalid/missing arguments produce diagnostic assistant text; unsatisfiable required tool choices produce HTTP 400. It never invents required values. External schema references are disabled.

For `briefly explore this project`, the built-in sequence emits a directory-listing call, waits for the matching `tool_call_id`, selects a README or manifest from the returned listing, emits a read call, and then summarizes the returned text. It can fall back to a supplied shell tool. Tool failure stops the sequence. A single smart tool call ends with a result summary after the agent returns its output. The simulator never runs these calls itself.

See [configuration reference](docs/configuration.md) for all fields, matching formulas, fixtures, and sequence transitions.

## Observe and intervene

In another terminal:

```bash
uv run progllm-sim repl
```

```text
requests --limit 10
request 1
response 1
matches 1
trace 1
rules
rule greeting
sequences
sequence inspect
sessions
session my-test
config
stats
```

To intervene in a specific pending request, first pause, then send the API request from the agent or another terminal. Its raw body is captured immediately. Find its ID with `requests`, queue an override, and release one request:

```text
pause
requests
override request:2 '{"content":"An explicitly overridden reply."}'
step 1
resume
```

Other explicit operations:

```text
force next greeting
override session:my-test '{"content":"A one-shot reply for this session."}'
inject next '{"status":429,"message":"simulated rate limit"}'
inject next '{"delay":0.2}'
inject next '{"truncate":100}'
inject next '{"malformed":true}'
controls
cancel 7
replay 1
compare 1 3
compare 1 3 --exact
quit
```

`next`, `request:ID`, and `session:ID` interventions are one-shot and audited. `step N` releases N requests through the processing gate in queue order; it requires paused processing. Replay defaults to a fresh session and records a new interaction with `replay_of`. Compare normalizes transport-generated IDs/timestamps unless `--exact` is used. Inspection commands read stored decisions and never rerun matching or advance sessions.

The REPL can also run a single command or read commands from stdin:

```bash
uv run progllm-sim repl --command 'stats'
printf 'requests\nstats\nquit\n' | uv run progllm-sim repl
```

Use `--no-control` for API-only serving. Optionally set `PROGLLM_CONTROL_TOKEN` in both processes to require a bearer token for control HTTP. The CLI disables HTTP access logs; journal headers redact authorization, cookies, API keys, tokens, and secrets. Exact request/response bodies remain available for debugging, including sensitive values deliberately sent inside a body.

See [control reference](docs/control.md) for command validation, audit records, pause semantics, and direct HTTP use.

## Storage and boundaries

SQLite stores interaction bodies as BLOBs, ordered request/response header pairs, rule decisions, chunk/event traces, session cursors, active sequences, and control audit records. `request`/`response` include decoded text and base64 for byte-exact recovery. Body whitespace, JSON escape spelling, and SSE bytes are preserved. Capture occurs at ASGI request/response boundaries; TCP framing and server-added HTTP transport headers are outside the journal.

Set `X-Simulator-Session` for independent test conversations. Without it, the simulator hashes the model and first user message; repeated conversations with the same root share state. Sessions and sequence progress survive restart. Pauses and pending controls expire on restart and remain in the audit history. Run one service process per database; multi-worker coordination is outside this implementation.

The protocol currently covers OpenAI Chat Completions, not Responses or native Messages endpoints. During implementation, the current `deepseek-harness` source was inspected: its built-in DeepSeek adapter uses native Messages. That adapter needs an OpenAI-compatible transport/plugin to target this simulator. The included demo and tests use Chat Completions directly.

## Verify and package

```bash
uv run pytest
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv build
```

Tests cover API validation and raw capture, text/tool SSE reconstruction, rules and similarity scores, schema conversion and ambiguous tools, multi-turn action sequences and error branches, durable state, replay/compare, REPL intervention and context isolation, plus real TCP serving and a separate REPL subprocess.

After dependencies are installed, `uv run --offline progllm-sim serve ...` and `uv run --offline pytest` require no external service. The runtime makes no external network requests; the separate REPL connects only to its configured control server.

[Architecture and implementation notes](docs/architecture.md) describe the component boundaries and inspected upstream libraries/projects.
