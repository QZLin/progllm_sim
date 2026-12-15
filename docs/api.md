# API reference

The API defaults to `http://127.0.0.1:9902`, with the independent control interface on port 9903. Requests and responses on every route are captured, including multipart uploads and streamed frames. Credentials in headers are redacted. HTTP errors use a JSON `error` object on the implemented endpoint families.

## Models

`GET /v1/models` returns an OpenAI model list with the configured `model`. `GET /v1/models/{id}` returns that model object, or JSON 404 for an unknown ID. Generation accepts any nonempty model name, so advertised catalog membership is not an admission requirement.

## Responses

`POST /v1/responses` uses the existing rule/intent/tool/sequence runtime. Responses tools use flat function schemas:

```json
{
  "model": "progllm-sim",
  "input": "read README.md",
  "tools": [{
    "type": "function",
    "name": "read_file",
    "description": "Read a text file",
    "parameters": {
      "type": "object",
      "properties": {"file_path": {"type": "string"}},
      "required": ["file_path"],
      "additionalProperties": false
    },
    "strict": true
  }]
}
```

The `output` array contains assistant `message` items with `output_text` parts and/or `function_call` items with `name`, JSON-string `arguments`, and `call_id`. Token usage reports `input_tokens`, `output_tokens`, details, and `total_tokens` using the same deterministic approximations as Chat Completions.

Continue a stored response using `previous_response_id` and return the agent's actual tool result:

```json
{
  "model": "progllm-sim",
  "previous_response_id": "resp_sim_1",
  "input": [{"type":"function_call_output","call_id":"call_1_0","output":"README contents"}],
  "tools": [{"type":"function","name":"read_file","parameters":{"type":"object","properties":{"file_path":{"type":"string"}},"required":["file_path"]}}]
}
```

Supported input forms include a string, message items (`system`, `developer`, `user`, `assistant`), function calls/results, and references to stored input/output item IDs. Reasoning replay items remain in recorded input metadata without decoding encrypted reasoning. Text and opaque image parts are accepted; image URLs are never fetched. File parts resolve uploaded UTF-8 text or inline base64 data. Unknown item/part types are rejected.

Without an explicit `X-Simulator-Session`, a continuation uses its stored parent's simulator session. An explicit header chooses the caller's session. New `instructions` apply only to the current request; the parent's instructions are not implicitly inherited. Function tool schemas must be supplied for each request that may emit a new tool call. `tool_choice` supports `auto`, `none`, `required`, and `{type:"function",name:"..."}`; `parallel_tool_calls=false` is enforced.

Responses are stored by default. `store=false` disables the retrievable Responses object/history; raw interaction captures and the simulator session journal still exist. Deleting an object removes it from the Responses API, leaving the immutable interaction capture available to the REPL.

| Route | Behavior |
| --- | --- |
| `GET /v1/responses/{id}` | Retrieve a stored response; unknown/deleted/nonstored IDs return 404. |
| `GET /v1/responses/{id}?stream=true` | Replay that object's named events. |
| `GET /v1/responses/{id}/input_items` | Inputs including inherited context; `limit` 1..100 (default 20), `order` asc/desc (default desc), `after` or `before` cursor. |
| `DELETE /v1/responses/{id}` | Delete the stored response object. |
| `POST /v1/responses/{id}/cancel` | Returns a diagnostic 400: completed synchronous responses are not background jobs. |

`stream=true` emits named SSE events with contiguous `sequence_number` values: `response.created`, `response.in_progress`, `response.output_item.added`, content-part/text deltas and done events, function-argument deltas/done, `response.output_item.done`, and terminal `response.completed`. A configured raw Chat fixture with `finish_reason=length` maps to `response.incomplete`. Responses uses these terminal events instead of Chat Completions' `[DONE]` sentinel. A normal HTTP error remains JSON even when streaming was requested.

Pause/step, overrides, forced rules, injected errors/delays/truncation, replay, and compare work on both generation protocols through the same explicit auditable controller. Metadata/file reads remain responsive while generation is paused.

The simulator supports synchronous/streaming text and function tools. Unsupported background jobs, hosted conversation/prompt IDs, built-in tools, structured-output formats, and remote file references receive explicit validation errors. Images remain opaque metadata; no OCR runs. Sampling/output-limit fields do not invoke a model or truncate configured responses.

## Files

`POST /v1/files` requires multipart fields `file` and `purpose`. Supported purposes are `assistants`, `batch`, `fine-tune`, `vision`, `user_data`, and `evals`. Exactly one upload is accepted per request. The file object reports its ID, original filename, byte count, creation timestamp, purpose, simulated `processed` status, and optional expiration. No training or file-analysis engine runs.

```bash
curl http://127.0.0.1:9902/v1/files -F purpose=user_data -F file=@README.md
curl http://127.0.0.1:9902/v1/files/file-sim-1/content
curl -X DELETE http://127.0.0.1:9902/v1/files/file-sim-1
```

`GET /v1/files` supports `limit` 1..10000 (default 10000), `order` asc/desc (default desc), `purpose`, and `after`. Pagination returns `data`, `has_more`, `first_id`, and `last_id`. `GET /v1/files/{id}` retrieves metadata; `/content` downloads exact bytes as `application/octet-stream`. Deleted/expired/unknown files return JSON 404.

Optional `expires_after` accepts a JSON form field or SDK-style `expires_after[anchor]`/`expires_after[seconds]` fields. The anchor is `created_at`; seconds must be 3600..2592000. Batch files expire after 30 days by default; other purposes persist until deleted unless an expiry is specified.

Uploads retain binary bytes, NULs, CRLF, and Unicode filenames in SQLite. The API never uses an uploaded filename as a local filesystem path. `max_body_bytes` limits the entire raw request, including multipart overhead; its default is 2,000,000 bytes and can be configured higher for larger fixtures.

Attach an uploaded text file to a Responses message:

```json
{"model":"progllm-sim","input":[{"role":"user","content":[{"type":"input_text","text":"Inspect this document"},{"type":"input_file","file_id":"file-sim-1"}]}]}
```

File references are decoded as UTF-8 text for matching; binary uploads remain downloadable but are rejected as text attachments. Inline `file_data` supports base64 or a `data:...;base64,...` URL. `file_url` is rejected and never fetched. Uploaded files and stored Responses objects survive service restarts.

## Compatibility checks

Tests cover both protocol formats, named SSE reconstruction, file lifecycle/pagination/expiry and exact multipart capture, multi-turn Responses sequences, persistence, and REPL intervention. Real HTTP checks with the official OpenAI Python SDK 3.69.1 covered model listing/retrieval, file upload/content/list/retrieve/delete and SDK expiry fields, Responses create/retrieve/input items, raw streaming, the SDK stream helper, function argument streaming, and `previous_response_id` continuation. The SDK is an optional client dependency; `uv run --with openai python examples/openai_client.py` runs the included demo against a running server.
