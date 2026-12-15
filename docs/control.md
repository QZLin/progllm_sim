# Independent control interface

Start `progllm-sim repl` in a separate process. Its `cmd2` frontend provides line editing, command/flag completion, and keyboard history, and communicates with the control HTTP listener, never the LLM API endpoints. The canonical control parser uses `shlex` and strict `argparse`; names are case-sensitive, option abbreviations are rejected, unknown arguments produce errors, and natural language is never interpreted. Original command text and JSON quoting are preserved through the frontend.

The REPL owns no API conversation or rule-matching context. Inspection reads SQLite/configuration records. Mutations enter through the controller and create control/event audit records. The API is running by default, whether or not a REPL is connected.

## Output

The default output is for people: `help` groups commands by purpose, `help COMMAND` shows validated syntax and an example, short lists use tables, and nested records use indented fields. Long values and captured bodies remain complete; multiline text keeps its line breaks. Terminal control characters are escaped and markup is treated literally.

Use `progllm-sim repl --json` for JSON results, including stdin scripts, or `progllm-sim repl --json --command stats` for a single JSON document. This is a frontend display option; control HTTP replies remain JSON in every mode. Output formatting never reruns matching or changes API state.

## Commands

| Command | Result |
| --- | --- |
| `help`, `help COMMAND` | Exact syntax; command-specific help is REPL-local. |
| `history [--clear]` | REPL-local accepted-command history; clear also resets keyboard history. |
| `requests [--limit N] [--session ID]` | Recent interactions; default limit 20. |
| `request ID` | Full capture, decoded/base64 bodies, redacted headers, recorded decision. |
| `response ID` | Captured response status, headers, decoded/base64 body. |
| `sessions`, `session ID` | Persisted turns, rule cursors, and active sequence state. |
| `trace ID` | Ordered event journal for the interaction. |
| `matches ID` | Stored rule checks, similarity, smart/tool decisions, and controls applied. |
| `rules`, `rule ID` | Loaded rules, including loaded fixture contents. |
| `sequences`, `sequence ID` | Configured sequences and built-in `@explore`. |
| `pause` | Close the processing gate and clear unused step permits. |
| `resume` | Open the gate and clear unused permits. |
| `step [N]` | Release N requests in gate queue order, default 1. Requires paused processing. |
| `override TARGET JSON` | Queue an inline response spec for one matching request. |
| `force TARGET RULE_ID` | Queue a specific known rule, bypassing its match conditions. |
| `inject TARGET JSON` | Queue an HTTP fault for one matching request. |
| `controls` | Audit list with `pending`, `applied`, `cancelled`, or `expired` status. |
| `cancel CONTROL_ID` | Cancel a pending one-shot intervention. |
| `replay ID [--session ID]` | Replay recorded Chat Completions or Responses bytes through current API processing; record a new interaction. |
| `compare LEFT RIGHT [--exact]` | Compare requests, statuses, and responses; emit a unified difference. |
| `config` | Loaded runtime configuration. |
| `stats` | Interaction/error/session counts, gate state, waiting IDs, queued controls. |
| `quit`, `exit` | REPL-local commands; do not stop the API. |

Positive numeric IDs/counts are validated as 1..1000000. JSON arguments must be quoted as one command argument, for example:

```text
override next '{"content":"reply with spaces"}'
```

Tab completion uses local command metadata and never makes a control HTTP request. Prefix completion does not enable abbreviated command execution: `requests --lim 5` is still rejected. Up/Down recalls typed input; `history` displays accepted control commands in issuance order, and does not execute them. Command history stays in memory, separate from API sessions, matches, and traces.

Only the documented control commands and local help/history/quit commands are exposed. cmd2's shell, Python, aliases, macros, redirection, script loading, settings, and history replay/edit/save operations are disabled. Quotes, JSON strings, semicolons, and shell-like text inside quoted response data remain literal data. Ctrl+D/EOF or `quit`/`exit` ends the REPL; Ctrl+C cancels the current input/command without stopping the API.

`--command` runs one validated REPL command, including local help/history, and returns exit code 2 for a rejected command. Interactive/stdin loops report errors and continue until quit or EOF. The HTTP interface supports root `help`; all REPL help and history commands are handled locally without HTTP.

## Targeting and faults

Targets are exact:

* `next`: first subsequently processed request.
* `request:ID`: a captured request currently waiting at the pause gate.
* `session:ID`: next subsequently processed request for that exact session.

Controls are one-shot. Multiple matching queued controls apply in issuance order; later overrides/forced rules replace earlier ones, and fault fields merge with later values winning. Injected HTTP status errors take precedence over response generation. An override takes precedence over a forced rule if both target the same request. The decision lists every applied control ID.

Fault JSON fields:

| Field | Validation/effect |
| --- | --- |
| `status` | Integer 400..599, returns an injected JSON error. |
| `message` | Optional string for that error. |
| `delay` | Number 0..60 seconds before generation/error. |
| `truncate` | Nonnegative integer; send at most this many response body bytes. SSE may end without `[DONE]`. |
| `malformed` | Boolean; replace the response body with invalid JSON/SSE. |

Unknown fields, empty fault objects, bad types, unavailable rules, completed request targets, and inline fixture paths are rejected. Use configured fixtures and `force` to serve external fixtures. Rejections create `control.rejected` events. Credentials in control authorization headers are never journaled.

## Pause and state semantics

Capture precedes parsing/admission: paused valid Chat Completions and Responses requests appear immediately in `requests` with null status. Validation errors, health, model/file queries, and stored-response retrieval remain responsive. A pause affects requests that have not passed the gate; it does not interrupt already admitted generation or token streaming. `step` controls request admission, not individual SSE frames or agent tools. Permits can be queued before a request arrives.

Requests in one session serialize state updates after admission. Inspecting requests, matching decisions, configuration, sessions, and statistics does not change turns or sequence cursors. An override leaves the active sequence/cursors in place while delivering one response. A forced sequence rule starts that sequence. A successful normal response commits state; generated HTTP errors do not. A deliberate truncated/malformed HTTP 200 response commits generated state.

Replay is an explicit mutating operation, uses current configuration and pending controls, and obeys the pause gate. Its default fresh session avoids modifying the source session. Replaying a request with previous tool results alone does not reconstruct missing session checkpoints; use a chosen session and replay the preceding requests in order when testing a multi-turn sequence. If replay is paused, another REPL or direct control client can step/resume it.

Default comparison removes response IDs and timestamps while retaining payload, usage, finish reasons, and SSE termination. `--exact` compares response text byte spelling, whitespace, and generated metadata. `raw_response_equal` always compares stored bytes; `request_equal` compares original request bytes. Source captures are never rewritten.

SQLite persists captures, events, sessions, and the audit history. Gate state and pending intervention queues are process-local. Restart opens the gate and marks stale pending controls expired.

## Direct control HTTP

Only the separate control listener exposes `POST /commands`:

```bash
curl http://127.0.0.1:9902/commands \
  -H 'Content-Type: application/json' \
  -d '{"arguments":["requests","--limit","5"]}'
```

Request JSON must contain exactly an `arguments` array of strings. Replies are `{"ok":true,"result":...}` or HTTP 400 `{"ok":false,"error":"..."}`. There is no fuzzy dispatch, arbitrary Python evaluation, shell command execution, or API-plane command endpoint.

Both listeners bind to loopback by default. To require authentication, set `PROGLLM_CONTROL_TOKEN` before starting the service and REPL (or choose `--control-token-env`/`--token-env`). Direct clients then use `Authorization: Bearer TOKEN`. Unauthenticated control requests return 401. `--no-control` runs the API without a control listener.
