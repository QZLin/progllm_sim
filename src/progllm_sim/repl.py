"""Separate developer REPL, communicating exclusively over control HTTP."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

from .control import HELP, parse_line


class ControlClient:
    def __init__(self, url: str = "http://127.0.0.1:8001", token: str | None = None):
        self.url = url.rstrip("/") + "/commands"
        self.token = token

    def execute(self, line: str) -> object:
        arguments = parse_line(line)
        headers = {"content-type": "application/json"}
        if self.token:
            headers["authorization"] = "Bearer " + self.token
        request = urllib.request.Request(
            self.url, json.dumps({"arguments": arguments}).encode(), headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=65) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                result = json.load(exc)
            except (ValueError, UnicodeDecodeError):
                raise ValueError(f"Control HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ValueError(f"Control connection failed: {exc}") from exc
        if not result.get("ok"):
            raise ValueError(result.get("error", "Control command rejected"))
        return result["result"]


def run_repl(client: ControlClient, command: str | None = None) -> int:
    if command is not None:
        try:
            print(json.dumps(client.execute(command), ensure_ascii=False, indent=2))
            return 0
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    interactive = sys.stdin.isatty()
    if interactive:
        print("progllm-sim control REPL. Type help for explicit commands; quit to exit.")
    while True:
        try:
            line = input("sim-control> " if interactive else "")
        except (EOFError, KeyboardInterrupt):
            if interactive:
                print()
            return 0
        if not line.strip():
            continue
        if line.strip() in {"quit", "exit"}:
            return 0
        try:
            result = {"help": HELP} if line.strip() == "help" else client.execute(line)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
