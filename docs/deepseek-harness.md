# Real DeepSeek Harness integration

The integration uses the published `@deepseek-ai/dsh@0.3.0-rc.2`, Node 24.22.3, and its shipped **headless** profile. The bundled `llm-pi-ai` adapter sends OpenAI Chat Completions to the simulator. No custom Agent loop, invented tool results, actual LLM, or model SDK inside the simulator is involved.

## Reproduce

With a supported Node version installed:

```bash
uv sync --locked
npm install --prefix .harness-deps --no-audit --no-fund @deepseek-ai/dsh@0.3.0-rc.2
uv run python examples/deepseek_harness_smoke.py --dsh .harness-deps/node_modules/@deepseek-ai/dsh/lib/bin.js --output .harness-evidence
```

These commands also work in PowerShell. `--node` selects a specific Node executable. `--output` must be fresh; omit it to create a temporary directory. Node/dsh are optional integration dependencies, not Python package runtime dependencies.

The script launches a separate simulator and real `dsh headless` subprocesses. It creates a README with the marker `PROGLLM_HARNESS_REAL_READ`, then retains each Agent's JSONL events, stderr, its profile overlay, the service TOML config, a SQLite capture database, and `report.json`. The harness profile's telemetry and native DeepSeek providers are disabled; the configured provider uses only a dummy key and the local simulator URL.

## Provider configuration

The service is configured with TOML. Harness itself requires a YAML patch overlay; a representative overlay is:

```yaml
- id: llm-pi-ai
  config:
    providers:
      simulator:
        api: openai-completions
        baseURL: http://127.0.0.1:9902/v1
        apiKeyEnv: PROGLLM_HARNESS_DUMMY_KEY
        headers:
          x-simulator-session: harness-demo
        timeoutMs: 15000
        streamIdleTimeoutMs: 15000
        retryPolicy:
          mode: normal
          maxRetries: 0
        models:
          - id: progllm-sim
            contextWindow: 131072
            maxTokens: 4096
- id: agent-default-model
  config:
    provider: simulator
    model: progllm-sim
- id: session-title-llm
  disabled: true
- id: llm-deepseek
  disabled: true
- id: llm-deepseek-account
  disabled: true
- id: otel
  disabled: true
- id: session-telemetry-otel
  disabled: true
```

Set the dummy key in the Harness process, then run `dsh headless --patch OVERLAY --json "briefly explore this project"` inside the target directory. Use distinct `x-simulator-session` values for independent Agent conversations. The smoke script does this for every case.

## Verified cases

| Case | Actual Agent interaction | Verification |
| --- | --- | --- |
| Exploration | `glob({path: ".", pattern: "**/*"})`, then `read({file_path: "./README.md"})`, then final assistant text. | Three completed SSE requests; both real tools complete; README marker appears in the final response. |
| Fixture | `hello simulator` with Harness's appended environment reminder. | Configured external text fixture wins; one request; Agent completes. |
| Intervention | Pause before the Agent request, inspect its raw pending capture, override `request:ID`, step once, resume. | Agent receives the exact overridden text; recorded decision names the control ID. |
| HTTP error | Inject HTTP 503 into the Agent's next request. | One JSON error response; real Harness exits nonzero with a final `reason.kind=error`, `status=503`. |

Initial real testing exposed two integration issues and produced focused regressions: Harness appends `<system-reminder>` as a user message, and its tool catalog includes `list_agents`, `job_list`, `glob`, `read`, and `read_image`. The new `last_prompt` scope identifies the actual task while preserving literal/raw scopes. File tool selection recognizes glob listing and avoids selecting agent/job lists or image readers for ordinary project exploration.

The smoke passed locally on Linux and in native Windows CI with Python 3.14, Node 24.22.3, and dsh 0.3.0-rc.2. The [Linux report](deepseek-harness-report.json) and [Windows report](deepseek-harness-windows-report.json) record all four cases; the Windows report links its actual CI job. Windows signal handling and PowerShell fallback/path behavior also have focused tests. Release validation retains full integration captures as artifacts and runs the Python suite on both platforms with Python 3.11 and 3.14.

Ordinary pushes and PRs use quick Linux checks. Real Harness smoke and Windows CI run automatically only for published releases. Request specific integration checks from **Actions → Full validation → Run workflow**, selecting the `harness` suite and a platform, or run `gh workflow run full.yml -f suite=harness -f platform=windows`. The `full` suite includes both Python and Harness checks; releases always run both on all platforms regardless of manual input defaults.
