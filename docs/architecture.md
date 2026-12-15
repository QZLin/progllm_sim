# Architecture and implementation notes

```mermaid
flowchart LR
  Agent[Code Agent] --> API[API listener :9901]
  API --> Capture[ASGI raw capture]
  Capture --> Runtime[API orchestration]
  Runtime --> Extract[API text extraction]
  Extract --> Rules[Rules and similarity]
  Runtime --> Smart[Smart intent and schema parser]
  Runtime --> Sequence[Persistent action sequences]
  Runtime --> Generate[Chat Completion and SSE generator]
  Generate --> Agent
  Developer[Developer] --> REPL[Separate strict command REPL]
  REPL --> Control[Control listener :9902]
  Control --> Operations[Auditable controller operations]
  Operations --> Runtime
  Capture --> Journal[(SQLite journal)]
  Runtime --> Journal
  Operations --> Journal
  Control --> Journal
```

## Components

| Module | Responsibility |
| --- | --- |
| `api.py` | Separate Starlette API/control apps; ASGI body and header capture; streaming responses. |
| `journal.py` | SQLite captures, event trace, sessions, Files BLOBs, Responses objects/history, header redaction, base64 inspection. |
| `extraction.py` | API message text extraction and configurable matching scopes. |
| `matching.py` | Deterministic string/token/character TF-IDF metrics. |
| `rules.py` | Priority/condition evaluation, complete rule trace, per-session response cursors. |
| `smart.py` | Small intent vocabulary, tool discovery/ranking, aliases, extraction, schema coercion/validation. |
| `sequences.py` | Configured state machines and built-in adaptive exploration; waits for agent-supplied tool results. |
| `responses.py` | OpenAI JSON and indexed SSE deltas; tool-choice checks; shared fault wire formatting. |
| `responses_api.py` | Responses input normalization, previous-response context, output items, named SSE, stored-response retrieval. |
| `files.py` | Multipart uploads, file metadata/listing, byte-exact content, expiry, and deletion. |
| `runtime.py` | Processing orchestration, per-session state serialization, explicit replay. |
| `control.py` | Strict command parsing, observation, admission gate, targeted one-shot interventions, audits. |
| `repl.py` | cmd2 stdin/interactive frontend, strict original-text dispatch over control HTTP, local command history and completion, no API context. |
| `repl_display.py` | Human help, tables and details, plus explicit JSON formatting; no dispatch or matching. |
| `config.py` | TOML/JSON/YAML validation and local eager fixture loading. |
| `cli.py` | `serve`, `validate`, `repl`, coordinated two-listener shutdown. |

The control parser never calls API text extraction, intent recognition, or matching to interpret a command. `matches` reads the stored decision. The only path that initiates API processing from control is the explicit audited `replay` command. Ordinary observation cannot advance an API session.

The API process owns configuration, controllers, and per-session locks. SQLite writes are synchronous, short, and protected with a lock; WAL allows external read-only inspection. One process owns session state transitions. No task scheduler, agent executor, evaluation framework, or model integration is included.

Raw request bytes are captured before JSON parsing or pause admission. Response bytes are collected at each ASGI body frame, with per-frame event metadata. The final journal row preserves exactly the concatenation sent by the application, including injected malformed/truncated data. If processing or delivery is cancelled, an abort event and partial capture remain. Header name/value order and duplicates survive; sensitive header values intentionally become `[REDACTED]`. HTTP transfer framing is handled by Uvicorn and is outside application capture.

## Inspected projects and reused libraries

The repository was initially empty. The following upstream sources informed the design:

* [deepseek-harness](https://github.com/deepseek-ai/deepseek-harness): inspected its fixed mock, native DeepSeek adapter, `llm-pi-ai`, headless profile, and filesystem tool schemas. Its bundled `llm-pi-ai` supports `api: openai-completions`, so the real headless Agent connects to this upstream without a custom adapter. [Integration evidence and reproduction](deepseek-harness.md) cover actual filesystem tool execution and control interventions. Harness reminder messages are retained in raw captures and separately excluded by the explicit `last_prompt` scope; file listing recognizes glob tools and avoids unrelated agent/job listing tools.
* [Starlette](https://github.com/encode/starlette): its lightweight ASGI application, streaming response, and test transport support fit separate listeners without a larger framework. FastAPI was also inspected; its extra request-model layer was unnecessary for retaining flexible raw API requests.
* Python standard library: SQLite, `tomllib`, `difflib`, regex, JSON, hashing, and urllib provide most functionality.
* [jsonschema](https://github.com/python-jsonschema/jsonschema): reused schema checking and instance validation instead of implementing a partial validator. External reference forms are rejected before any validation.
* Uvicorn serves ASGI; PyYAML supports optional YAML configs; python-multipart supports Starlette's upload parser; cmd2 supplies the independent REPL frontend. Control command parsing remains standard-library shlex/argparse, and frontend completion does not run matching or contact the API. HTTPX, pytest, pytest-asyncio, and Ruff are development dependencies. The official OpenAI Python SDK was used for optional real-HTTP compatibility checks and is not a simulator runtime dependency.

No upstream harness source is bundled or executed. The runtime imports no LLM SDK, model library, tokenizer download, GPU stack, or outbound HTTP client. The REPL's standard-library client talks only to the explicitly configured control URL.
