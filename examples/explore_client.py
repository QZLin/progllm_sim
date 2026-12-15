"""Demo agent: sends fixed tool results; it never reads or executes local tools."""

import json
from pathlib import Path
from urllib.request import Request, urlopen

payload = json.loads(Path(__file__).with_name("explore_request.json").read_text())
for _ in range(4):
    request = Request(
        "http://127.0.0.1:9120/v1/chat/completions",
        json.dumps(payload).encode(),
        {"content-type": "application/json", "x-simulator-session": "exploration-demo"},
    )
    with urlopen(request) as response:
        completion = json.load(response)
    message = completion["choices"][0]["message"]
    print(json.dumps(message, indent=2))
    payload["messages"].append(message)
    if not message.get("tool_calls"):
        break
    for call in message["tool_calls"]:
        result = (
            '["README.md", "src", "pyproject.toml"]'
            if call["function"]["name"] == "list_directory"
            else "# Demo project\nA small Python package. Tests: uv run pytest."
        )
        payload["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": result})
