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

The API listens on `http://127.0.0.1:9901`, the control interface on `http://127.0.0.1:9902`. Configure an OpenAI client with base URL `http://127.0.0.1:9901/v1` and any dummy API key. Any requested model name is accepted; `/v1/models` lists the configured model. Both Chat Completions and Responses are supported.

**VS Code / Codespaces port forwarding:** When local VS Code connects to a GitHub Codespace, automatic port forwarding can occupy local ports `9901` and `9902`, even when no simulator is running locally. If a local instance reports that a port is already in use, open VS Code's **Ports** view and select **Stop Forwarding Port** for the affected port, or stop the simulator instance running in the Codespace (Ctrl+C in its terminal). To prevent new automatic forwards, set `remote.autoForwardPorts` to `false`; existing forwards must still be stopped separately.

本地 VS Code 连接 Codespace 时，自动端口转发可能占用本地端口。遇到端口被占用时，请在 **Ports（端口）** 面板关闭对应端口的转发，或停止 **Codespace 中正在运行的实例**，再启动本地实例。

```bash
curl http://127.0.0.1:9901/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Simulator-Session: my-test' \
  -d '{"model":"progllm-sim","messages":[{"role":"user","content":"hello simulator"}]}'

# An exploration request using schemas supplied by the agent:
curl http://127.0.0.1:9901/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Simulator-Session: exploration' \
  --data-binary @examples/explore_request.json

# Complete the exploration loop using fixed, simulated agent tool results:
uv run python examples/explore_client.py
```

Add `"stream": true` to request SSE. Streaming includes role/content deltas, indexed tool calls with argument deltas, finish reasons, optional `stream_options.include_usage`, and `[DONE]`. HTTP errors are returned as JSON with an `error` object. `tool_choice` (`auto`, `none`, `required`, named function) and `parallel_tool_calls=false` are respected. Only `n=1` is supported. Sampling/token-limit fields are accepted but do not invoke sampling or truncate configured replies. Usage counts are deterministic character-based approximations.

## Models, Responses, and Files

| Endpoint | Behavior |
| --- | --- |
| `GET /v1/models`, `GET /v1/models/{id}` | List and inspect the configured model. Unknown IDs return JSON 404. |
| `POST /v1/responses` | Generate text or function calls using the same rules, smart mode, sequences, and explicit controls. |
| `GET /v1/responses/{id}` | Retrieve a stored response; `?stream=true` returns its named SSE events. |
| `GET /v1/responses/{id}/input_items` | Inspect input items with cursor pagination. |
| `DELETE /v1/responses/{id}` | Delete the stored response object. |
| `POST /v1/files`, `GET /v1/files` | Multipart upload and paginated listing with purpose/order filters. |
| `GET /v1/files/{id}`, `GET /v1/files/{id}/content` | Inspect metadata or download exact original bytes. |
| `DELETE /v1/files/{id}` | Delete the uploaded file object. |

Responses accepts string input, message lists, function-call history/results, and `previous_response_id`. Uploaded UTF-8 text files can be attached as `input_file` parts. Responses streaming uses named events such as `response.output_text.delta`, `response.function_call_arguments.delta`, and terminal `response.completed`; it does not use the Chat Completions `[DONE]` marker. Response objects and uploaded bytes survive restart in SQLite.

```bash
curl http://127.0.0.1:9901/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"progllm-sim","input":"hello simulator"}'
curl http://127.0.0.1:9901/v1/files -F purpose=user_data -F file=@README.md

# Optional official-SDK example; the server itself does not depend on this SDK:
uv run --with openai python examples/openai_client.py
```

See the [API reference](docs/api.md) for request formats, retention, streaming, attachment limits, and protocol boundaries.

## Windows

The CLI uses portable signal handlers and supports Ctrl+C on Windows. Python 3.11+ and `uv` are required; the same install, serve, and REPL commands work in PowerShell:

```powershell
uv sync --locked
uv run progllm-sim serve --config examples/windows.toml
# In a separate terminal:
uv run progllm-sim repl
```

The REPL uses `cmd2` for line editing, Tab completion of command names/flags, and Up/Down command history. `help COMMAND` shows exact argument syntax; `history` lists this REPL's accepted commands and `history --clear` clears its local history. History is kept in memory and does not replay API operations or share the agent's conversation state. The existing strict control parser still validates every command; shell/Python execution, aliases, macros, redirection, and script-loading commands are disabled.

[examples/windows.toml](examples/windows.toml) sets `tool_shell = "powershell"` so exploration's shell fallback generates `Get-ChildItem`, `Get-Content`, and `Select-String` calls. The setting describes the **agent's shell**, independently of the simulator's host OS; keep `posix` when the agent uses Bash. Dedicated file tools work in either case. Windows drive/UNC paths and quoted paths with spaces are retained. Optional control authentication uses `$env:PROGLLM_CONTROL_TOKEN = "local-token"` in both terminals. Release and on-demand CI cover Windows and Linux on Python 3.11 and 3.14.

## Program responses with TOML

[examples/simulator.toml](examples/simulator.toml) is a working configuration with text/JSON fixtures, a fuzzy rule, a cycling response list, and a branched action sequence. TOML is preferred; JSON and YAML are also supported. Fixtures resolve relative to the configuration file and are loaded during validation/startup.

```toml
mode = "hybrid"
stream_chunk_size = 16

[[rules]]
id = "project-status"
priority = 100
[rules.match]
scope = "last_prompt"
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

All rule match fields and conditions are combined with AND. Higher priority wins; ties follow configuration order. The default `last_prompt` scope ignores separate user messages fully wrapped in `<system-reminder>` or `<environment_context>` tags, such as Harness runtime reminders. Literal last user/message, all users, full conversation, tool results, and raw body scopes remain selectable. Rules support exact text, substrings, regex, token inclusion, intent, and fuzzy similarity. Every rule's checks and component scores are recorded, including losing rules.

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
help requests
history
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

The REPL defaults to human-readable output: grouped help with examples, tables for short lists, and expanded details for nested or multiline records. Captured response text is displayed without escaping newlines or interpreting markup, and is never truncated; terminal control characters are escaped. It can also run one command with `--command`, or read commands from stdin without a prompt/banner. Use `--json` explicitly for machine-readable output:

```bash
uv run progllm-sim repl --command 'help override'
uv run progllm-sim repl --command 'stats'
uv run progllm-sim repl --json --command 'stats'
printf 'requests\nstats\nquit\n' | uv run progllm-sim repl
```

Use `--no-control` for API-only serving. Optionally set `PROGLLM_CONTROL_TOKEN` in both processes to require a bearer token for control HTTP. The CLI disables HTTP access logs; journal headers redact authorization, cookies, API keys, tokens, and secrets. Exact request/response bodies remain available for debugging, including sensitive values deliberately sent inside a body.

See [control reference](docs/control.md) for command validation, audit records, pause semantics, and direct HTTP use.

## Storage and boundaries

SQLite stores interaction bodies as BLOBs, ordered request/response header pairs, rule decisions, chunk/event traces, session cursors, active sequences, control audit records, uploaded file bytes, and stored Responses objects. `request`/`response` include decoded text and base64 for byte-exact recovery. Body whitespace, JSON escape spelling, multipart payloads, and SSE bytes are preserved. Capture occurs at ASGI request/response boundaries; TCP framing and server-added HTTP transport headers are outside the journal.

Set `X-Simulator-Session` for independent test conversations. Without it, the simulator hashes the model and first user message; repeated conversations with the same root share state. Sessions and sequence progress survive restart. Pauses and pending controls expire on restart and remain in the audit history. Run one service process per database; multi-worker coordination is outside this implementation.

The protocol covers OpenAI Chat Completions, Responses, and Files. DeepSeek Harness was tested through its bundled `llm-pi-ai` plugin using `api: openai-completions`; its native DeepSeek adapter uses a different Messages protocol. See the [real Harness smoke](docs/deepseek-harness.md) for the tested configuration and request traces.

## Real DeepSeek Harness smoke

Install a supported Node version (tested with 24.22.3), then run this optional integration check:

```bash
npm install --prefix .harness-deps --no-audit --no-fund @deepseek-ai/dsh@0.3.0-rc.2
uv run python examples/deepseek_harness_smoke.py --dsh .harness-deps/node_modules/@deepseek-ai/dsh/lib/bin.js --output .harness-evidence
```

It launches real `dsh headless` processes and a local simulator, creates an isolated project, and verifies actual `glob`/`read` tool execution, fixture matching, pause/step/targeted override, and an injected HTTP 503. Only Harness executes its filesystem tools. The simulator remains an upstream response generator. JSONL Agent events, raw SQLite captures, overlays, and a report are retained under the fresh output directory. CI runs this smoke on releases or when requested manually; Node/dsh are not simulator runtime dependencies.

## CI tiers

| Trigger | Checks |
| --- | --- |
| Push / pull request | One Linux/Python 3.14 job: Ruff, both example configs, and marked core smoke tests. |
| Published GitHub release | Full Python suite and builds on Linux/Windows × Python 3.11/3.14, plus real Harness smoke on both platforms. |
| Manual `Full validation` | Choose `python`, `harness`, or `full`, and `linux`, `windows`, or `all`. Defaults to Python tests on Linux. |

Local quick checks use `uv run pytest -m smoke -q`; `uv run pytest` still runs the full Python suite. Ordinary pushes do not install Node/dsh or run Windows jobs. A tag push alone does not trigger comprehensive validation; publishing a GitHub release does.

Run selected CI checks from **Actions → Full validation → Run workflow**, or with GitHub CLI:

```bash
gh workflow run full.yml -f suite=python -f platform=windows
gh workflow run full.yml -f suite=harness -f platform=linux
gh workflow run full.yml -f suite=full -f platform=all
```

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
