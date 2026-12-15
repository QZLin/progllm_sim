"""Human-facing presentation only; no control dispatch or API matching state."""

from __future__ import annotations

import json
import unicodedata


# Syntax continues to come from the strict control parsers.
COMMANDS = {
    "requests": (
        "List captured requests (default: latest 20).",
        "requests --limit 5 --session my-test",
    ),
    "request": ("Inspect original request/response data and the stored decision.", "request 1"),
    "response": ("Inspect response status, headers, text and base64 bytes.", "response 1"),
    "sessions": ("List recorded API sessions.", "sessions"),
    "session": ("Inspect a session's turn, cursors and active sequence.", "session my-test"),
    "trace": ("Show recorded processing events for an interaction.", "trace 1"),
    "matches": ("Inspect stored matching decisions and confidence scores.", "matches 1"),
    "rules": ("List configured response rules.", "rules"),
    "rule": ("Inspect a configured rule by ID.", "rule greeting"),
    "sequences": ("List configured and built-in action sequences.", "sequences"),
    "sequence": ("Inspect the steps of an action sequence.", "sequence @explore"),
    "pause": ("Pause admission to API processing; capture continues.", "pause"),
    "resume": ("Resume API processing and release waiting requests.", "resume"),
    "step": ("While paused, admit N waiting requests in queue order (default: 1).", "step 1"),
    "override": (
        "Queue a one-shot response override.",
        'override next \'{"content":"Hello from the simulator"}\'',
    ),
    "force": ("Queue a one-shot forced rule.", "force session:my-test greeting"),
    "inject": (
        "Queue a one-shot HTTP failure or delay.",
        'inject next \'{"status":503,"message":"Unavailable"}\'',
    ),
    "controls": ("Inspect auditable control operations and their status.", "controls"),
    "cancel": ("Cancel a pending control operation.", "cancel 1"),
    "replay": (
        "Process captured bytes again; default: a fresh session. Obeys pause.",
        "replay 1 --session replay-test",
    ),
    "compare": ("Compare captures; --exact retains generated IDs and timestamps.", "compare 1 2"),
    "config": ("Inspect runtime configuration.", "config"),
    "stats": ("Show counts, pause state, waiting requests and pending controls.", "stats"),
    "help": ("Show this overview or exact command syntax.", "help override"),
    "history": (
        "List or clear this REPL's local command history; never replay it.",
        "history --clear",
    ),
    "quit": ("Exit this REPL; the API continues independently.", "quit"),
    "exit": ("Exit this REPL; the API continues independently.", "exit"),
}

GROUPS = {
    "Inspect interactions": (
        "requests",
        "request",
        "response",
        "sessions",
        "session",
        "trace",
        "matches",
    ),
    "Inspect configuration": ("rules", "rule", "sequences", "sequence", "config", "stats"),
    "Control processing": (
        "pause",
        "resume",
        "step",
        "override",
        "force",
        "inject",
        "controls",
        "cancel",
    ),
    "Replay and compare": ("replay", "compare"),
    "Local REPL": ("help", "history", "quit", "exit"),
}

TARGET_HELP = "TARGET: next | request:ID | session:ID. Interventions are one-shot and audited."


def help_text(parsers: dict, command: str | None = None) -> str:
    if command is not None:
        description, example = COMMANDS[command]
        syntax = (
            parsers[command].format_help().rstrip().replace("usage: control ", "usage: ", 1)
            if command in parsers and command != "help"
            else f"usage: {command}"
            + {"help": " [COMMAND]", "history": " [--clear]"}.get(command, "")
        )
        extra = "\n\n" + TARGET_HELP if command in {"override", "force", "inject"} else ""
        return f"{command} — {description}\n\n{syntax}{extra}\n\nExample:\n  {example}"
    lines = ["Explicit commands (case-sensitive)", "Use help COMMAND for arguments and examples."]
    for group, names in GROUPS.items():
        lines.extend(["", group])
        for name in names:
            lines.append(f"  {name:<10} {COMMANDS[name][0]}")
    lines.extend(
        [
            "",
            TARGET_HELP,
            "Quote JSON payloads as one argument. Example:",
            "  " + COMMANDS["override"][1],
            "",
            "Pause walkthrough: pause → inspect requests → step 1 → resume.",
            "Tab completes command names and flags; Up/Down navigates local history.",
            "Output is human-readable by default. Start repl --json for JSON output.",
        ]
    )
    return "\n".join(lines)


def _literal(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    # Keep captured text literal, including markup, but neutralize terminal controls.
    return "".join(
        f"\\x{ord(char):02x}" if unicodedata.category(char) == "Cc" and char not in "\n\t" else char
        for char in str(value)
    )


def _width(text: str) -> int:
    return sum(
        0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1
        for c in text
    )


def _table(rows: list[dict]) -> str | None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    cells = [[_literal(row.get(key)) for key in keys] for row in rows]
    if any(isinstance(value, (dict, list)) for row in rows for value in row.values()):
        return None
    if any("\n" in cell or "\t" in cell or _width(cell) > 60 for row in cells for cell in row):
        return None  # Details preserve long and multiline values without truncation.
    headings = [_literal(key).replace("_", " ").upper() for key in keys]
    widths = [
        max(_width(headings[i]), *(_width(row[i]) for row in cells)) for i in range(len(keys))
    ]
    if sum(widths) + 2 * len(keys) > 140:
        return None

    def line(row):
        return "  ".join(
            cell + " " * (width - _width(cell)) for cell, width in zip(row, widths, strict=True)
        ).rstrip()

    return "\n".join(
        [line(headings), line(["-" * width for width in widths]), *(line(row) for row in cells)]
    )


def human_text(value: object, indent: int = 0) -> str:
    prefix = " " * indent
    if isinstance(value, dict):
        if not value:
            return prefix + "(empty)"
        lines = []
        for key, item in value.items():
            label = _literal(key).replace("_", " ")
            if isinstance(item, (dict, list)) or "\n" in _literal(item):
                lines.append(f"{prefix}{label}:")
                lines.append(human_text(item, indent + 2))
            else:
                lines.append(f"{prefix}{label}: {_literal(item)}")
        return "\n".join(lines)
    if isinstance(value, list):
        if not value:
            return prefix + "(none)"
        if all(isinstance(item, dict) and item for item in value):
            table = _table(value)
            if table is not None:
                return "\n".join(prefix + line for line in table.splitlines())
        return "\n".join(
            f"{prefix}[{index}]\n{human_text(item, indent + 2)}"
            for index, item in enumerate(value, 1)
        )
    return "\n".join(prefix + line for line in _literal(value).split("\n"))


def format_output(result: object, *, json_output: bool = False) -> str:
    if json_output:
        return json.dumps(result, ensure_ascii=False, indent=2)
    if isinstance(result, dict) and set(result) == {"help"}:
        return _literal(result["help"])
    return human_text(result)
