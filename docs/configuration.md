# Configuration reference

Use `progllm-sim validate CONFIG` before serving. TOML is preferred; `.json`, `.yaml`, and `.yml` work too. Unknown fields and invalid types are rejected. All fixtures are read once at startup. No config reload occurs implicitly.

## Top-level fields

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `hybrid` | `hybrid`, `smart`, `fixture`, or `echo`. |
| `model` | `progllm-sim` | Model advertised by `/v1/models`. Requests may use any model. |
| `tool_shell` | `posix` | Agent shell for generated fallback calls: `posix` or `powershell`. Independent of the simulator host OS. |
| `rules` | `[]` | Rules in declaration order. |
| `sequences` | `{}` | Named action sequences. |
| `stream_chunk_size` | `32` | Positive number of characters per text/argument delta. |
| `stream_delay` | `0` | Seconds between SSE frames, 0..60. |
| `max_body_bytes` | `2000000` | Maximum accepted API request body size. Oversized bodies are captured and return 413. |
| `fallback` | Diagnostic text | Reply when smart mode recognizes no intent or explicit tool. |

## Rules

Each rule requires a unique nonempty `id` and exactly one of `response`, `responses`, or `sequence`. `priority` defaults to 0; higher values win and equal values keep declaration order. Omitted `match` and `conditions` match every request.

```toml
[[rules]]
id = "first-turn-search"
priority = 20
[rules.match]
scope = "last_prompt"
tokens = ["search"]
[rules.conditions]
turn = 1
min_messages = 1
tool_names = ["search_code"]
[rules.response.tool]
intent = "search"
name = "search_code"
arguments = { pattern = "TODO", path = "." }
```

`match` fields:

| Field | Meaning |
| --- | --- |
| `scope` | `last_prompt` (default), `last_user`, `last_message`, `users`, `conversation`, `tool_results`, `raw`. |
| `exact` | Whole extracted text equality. Whitespace is significant. |
| `contains` | String or list of required substrings. |
| `regex` | Python regular expression. Compiled at config validation. |
| `tokens` | String or string list whose word tokens must all appear. |
| `fuzzy` | Target string scored against extracted text. |
| `threshold` | Minimum fuzzy combined score, 0..1; default 0.65. |
| `intent` | One of `explore`, `list`, `read`, `search`, `run`, `write`. |
| `case_sensitive` | Default false; applies to exact, contains, and regex. Token and fuzzy metrics use case folding. |

All supplied fields are ANDed. Text parts in multimodal messages contribute their text; image/audio URLs do not. Multi-message scopes join text with `\n`. `raw` decodes the unchanged request body as UTF-8 for matching; the underlying journal retains bytes even for invalid UTF-8.

`last_prompt` selects the last user message that is not fully wrapped in `<system-reminder>...</system-reminder>` or `<environment_context>...</environment_context>`. This separates an actual agent task from appended runtime metadata. `last_user` remains the literal last user message, and full-history/raw scopes include those reminders. Smart mode uses `last_prompt`; Echo mode uses literal `last_user`. Recorded decisions identify ignored reminder message indexes. No message or original request byte is deleted from captures.

`conditions` fields:

| Field | Meaning |
| --- | --- |
| `min_messages`, `max_messages` | Bounds on the supplied message count. |
| `turn` | One-based successful response attempt in this session. |
| `tool_names` | List of function names that must be present in supplied tools. |
| `roles` | List of message roles that must occur in the request. |
| `tool_result_contains` | Case-sensitive substring in joined tool/function results. |

Errors do not commit turn increments, rule cursors, or action-sequence progress. An injected malformed/truncated HTTP 200 response still commits its generated session state.

## Similarity and smart decisions

Fuzzy matching reports all components:

* `string`: `difflib.SequenceMatcher` ratio on case-folded strings.
* `tokens`: Jaccard overlap of word-token sets.
* `ngram_tfidf`: cosine similarity of character 2/3/4-gram vectors. Text is case-folded and whitespace collapsed. Term frequency is `1 + log(count)`; IDF is `1 + log((1 + document_count)/(1 + document_frequency))` over configured fuzzy targets.
* `combined`: `0.4 * string + 0.25 * tokens + 0.35 * ngram_tfidf`, rounded to six decimals.

Rule priority determines selection, not the largest fuzzy score. `matches ID` shows all checks and scores. Smart recognition reports vocabulary evidence, intent candidates, and confidence. Tool selection reports each candidate's score, rejected schemas, selected name, inferred arguments, and validation failures. Confidence is an explainable heuristic, not a statistical probability.

Tool parameter aliases include command/cmd/shell_command/script, path/file_path/filename/directory, pattern/query/search_term/regex, content/text/data, and cwd/workdir/working_directory. An exact supplied property name takes precedence. Explicit rule arguments override text extraction. JSON objects and `key=value` expressions override inferred defaults. Schema defaults may fill absent values; required parameters otherwise remain missing. Integer, number, boolean, null, array, object, union, enum validation, and local JSON Schema references are supported. Remote reference forms are rejected before validation.

## Responses and fixtures

```toml
[[rules]]
id = "rotating"
responses = ["first", { fixture = "fixtures/reply.json" }, "last"]
repeat = "cycle"
[rules.match]
exact = "next"
```

`responses` keeps a cursor per rule per session. `repeat` is `last` (default), `cycle`, or `error` (HTTP 409 after exhaustion).

A response can be a string or an object:

| Field | Meaning |
| --- | --- |
| `content` | Exact assistant text (JSON fixtures may use null for tool-only responses). |
| `template` | Text using Python `string.Template` syntax. |
| `fixture` | Sole field: local text file or `.json` response spec. Text fixtures preserve line endings. |
| `tool` | `{intent, name?, arguments?}`; dynamically selects and validates a request-supplied tool. |
| `tool_calls` | Explicit OpenAI call list, including unique call IDs and JSON argument strings; validated against supplied schemas. |
| `raw` | Complete Chat Completion JSON object with `id`, `object`, `created`, `model`, and nonempty `choices`. Passed through as JSON; tools still validated. |
| `status`, `body` | Configured HTTP error status (400..599) and JSON body. |

Template variables: `${text}`, `${tool_result}`, `${session}`, `${turn}`, `${model}`. Use `$$` for a literal dollar sign. Unknown variables produce a diagnostic HTTP 400. Templates do not evaluate Python expressions. Only `template` content is expanded for normal rule responses; fixed `content` stays literal.

Example JSON fixture:

```json
{"content":"A precise fixture reply."}
```

## Action sequences

```toml
[[rules]]
id = "inspect"
sequence = "inspection"
[rules.match]
exact = "inspect now"

[sequences.inspection]
steps = [
  { tool = { intent = "list", arguments = { path = "." } }, on_error = 2 },
  { response = { content = "Files: ${tool_result}" }, next = 3 },
  { response = { content = "Listing failed: ${tool_result}" }, next = 3 },
  { response = { content = "Inspection finished." } },
]
```

Each step has exactly one `tool` or `response`. `next` and `on_error` are zero-based step indexes; by default a successful step advances to the following step. An unhandled tool error ends the sequence with diagnostic text. Leaving the last step ends the sequence. A response step advances once per API request; a tool step advances only when all its pending tool-call IDs have matching results in the agent's supplied history.

While a sequence is active, subsequent requests continue it before starting another ordinary rule. An explicitly forced rule may replace it. Overrides supply one response without advancing it. Missing tool results yield a waiting message without another call. All sequence step strings support the normal template variables plus `${step}`; `${tool_result}` is the result of the previous tool step. JSON results with an `error`, `is_error=true`, `success=false`, or nonzero `exit_code`, and common explicit error text, trigger error transitions.

The reserved built-in `@explore` sequence is inspectable through the control interface. It lists files, reads a README/manifest actually present in the listing, then summarizes the supplied result. Unknown tools, ambiguous candidates, absent required arguments, and failed tool results stop safely. No sequence performs local file access or command execution on behalf of the agent.
