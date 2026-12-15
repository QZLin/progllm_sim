"""Deterministic control plane. No conversational input or matching engine calls."""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import re
import shlex

from .config import response_spec
from .journal import Journal


class CommandParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs["allow_abbrev"] = False
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> None:
        raise ValueError(message)

    def exit(self, status: int = 0, message: str | None = None) -> None:
        raise ValueError(message or "Use the help command")


def positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive integer") from exc
    if not 1 <= value <= 1_000_000:
        raise argparse.ArgumentTypeError("Expected integer 1..1000000")
    return value


def _parsers() -> tuple[CommandParser, dict[str, CommandParser]]:
    root = CommandParser(prog="control", add_help=False)
    subs = root.add_subparsers(dest="command", required=True, parser_class=CommandParser)
    for name in (
        "help",
        "sessions",
        "rules",
        "sequences",
        "pause",
        "resume",
        "config",
        "stats",
        "controls",
    ):
        subs.add_parser(name, add_help=False)
    for name in ("request", "response", "trace", "matches", "cancel"):
        p = subs.add_parser(name, add_help=False)
        p.add_argument("id", type=positive)
    for name in ("session", "rule", "sequence"):
        p = subs.add_parser(name, add_help=False)
        p.add_argument("id")
    p = subs.add_parser("requests", add_help=False)
    p.add_argument("--limit", type=positive, default=20)
    p.add_argument("--session")
    p = subs.add_parser("step", add_help=False)
    p.add_argument("count", nargs="?", type=positive, default=1)
    for name in ("override", "force", "inject"):
        p = subs.add_parser(name, add_help=False)
        p.add_argument("target")
        p.add_argument("value")
    p = subs.add_parser("replay", add_help=False)
    p.add_argument("id", type=positive)
    p.add_argument("--session")
    p = subs.add_parser("compare", add_help=False)
    p.add_argument("left", type=positive)
    p.add_argument("right", type=positive)
    p.add_argument("--exact", action="store_true")
    return root, subs.choices


def parser() -> CommandParser:
    return _parsers()[0]


def command_parsers() -> dict[str, CommandParser]:
    """Fresh strict parsers for control commands; shared metadata, no API matching state."""
    return _parsers()[1]


def parse_tokens(arguments: list[str]) -> dict:
    if not isinstance(arguments, list) or not all(isinstance(x, str) for x in arguments):
        raise ValueError("arguments must be a list of strings")
    return vars(parser().parse_args(arguments))


def parse_line(line: str) -> list[str]:
    arguments = shlex.split(line)
    parse_tokens(arguments)
    return arguments


HELP = """Explicit commands (case-sensitive):
requests [--limit N] [--session ID] | request ID | response ID
sessions | session ID | trace ID | matches ID
rules | rule ID | sequences | sequence ID
pause | resume | step [N]
override TARGET JSON | force TARGET RULE_ID | inject TARGET JSON
controls | cancel CONTROL_ID
replay ID [--session ID] | compare LEFT_ID RIGHT_ID [--exact]
config | stats | help
TARGET = next | request:ID | session:ID. Interventions are one-shot.
REPL-only commands: quit, exit.
"""


def target_matches(target: str, iid: int, session: str) -> bool:
    return target == "next" or target == f"request:{iid}" or target == f"session:{session}"


class Controller:
    def __init__(self, runtime):
        self.runtime = runtime
        self.journal: Journal = runtime.journal
        self.paused = False
        self.permits = 0
        self.waiting: list[tuple[int, str]] = []
        self.condition = asyncio.Condition()
        self.pending: list[dict] = []
        # Durable records survive; process-local interventions never silently reactivate.
        self.journal.execute("UPDATE controls SET status='expired' WHERE status='pending'")

    async def admit(self, iid: int, session: str) -> None:
        async with self.condition:
            self.waiting.append((iid, session))
            self.journal.event("processing.waiting", {}, iid, session)
            try:
                await self.condition.wait_for(
                    lambda: not self.paused or self.permits > 0 and self.waiting[0][0] == iid
                )
                if self.paused:
                    self.permits -= 1
                self.journal.event("processing.admitted", {"paused": self.paused}, iid, session)
            finally:
                self.waiting.remove((iid, session))
                self.condition.notify_all()

    def consume(self, iid: int, session: str) -> dict:
        result: dict = {"ids": []}
        for op in list(self.pending):
            if target_matches(op["target"], iid, session):
                self.pending.remove(op)
                result["ids"].append(op["id"])
                if op["command"] == "inject":
                    result["fault"] = {**result.get("fault", {}), **op["value"]}
                else:
                    result["override" if op["command"] == "override" else "rule"] = op["value"]
                self.journal.execute("UPDATE controls SET status='applied' WHERE id=?", (op["id"],))
                self.journal.event("control.applied", op, iid, session)
        return result

    def audit(self, command: str, args: dict, status: str = "applied") -> int:
        cid = self.journal.execute(
            "INSERT INTO controls(created,command,args,status) VALUES(strftime('%s','now'),?,?,?)",
            (command, json.dumps(args), status),
        )
        self.journal.event("control." + status, {"id": cid, "command": command, "args": args})
        return cid

    def _operation(self, command: str, args: dict) -> dict:
        target = args["target"]
        if target != "next" and not re.fullmatch(r"(?:request:[1-9]\d*|session:.{1,200})", target):
            raise ValueError("Target must be next, request:ID or session:ID")
        if target.startswith("request:"):
            row = self.journal.interaction(int(target.split(":", 1)[1]))
            if row["status"] is not None or not any(i == row["id"] for i, _ in self.waiting):
                raise ValueError("Request targets require a request waiting at the pause gate")
        if command == "force":
            value = args["value"]
            if value not in {r["id"] for r in self.runtime.config.rules}:
                raise ValueError("Unknown rule")
        else:
            try:
                value = json.loads(args["value"])
            except json.JSONDecodeError as exc:
                raise ValueError("Expected valid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            if command == "override":
                if "fixture" in value:
                    raise ValueError("Control overrides must be inline; use configured fixtures")
                from pathlib import Path

                value = response_spec(value, Path.cwd())
            else:
                if (
                    set(value) - {"status", "message", "delay", "truncate", "malformed"}
                    or not value
                ):
                    raise ValueError("Fault fields: status, message, delay, truncate, malformed")
                if "status" in value and (
                    type(value["status"]) is not int or not 400 <= value["status"] <= 599
                ):
                    raise ValueError("status must be 400..599")
                if "delay" in value and (
                    type(value["delay"]) not in (int, float) or not 0 <= value["delay"] <= 60
                ):
                    raise ValueError("delay must be 0..60 seconds")
                if "truncate" in value and (
                    type(value["truncate"]) is not int or value["truncate"] < 0
                ):
                    raise ValueError("truncate must be a nonnegative byte count")
                if "malformed" in value and type(value["malformed"]) is not bool:
                    raise ValueError("malformed must be boolean")
                if "message" in value and not isinstance(value["message"], str):
                    raise ValueError("message must be a string")
        cid = self.audit(command, args, "pending")
        self.pending.append({"id": cid, "command": command, "target": target, "value": value})
        return {"control": cid, "status": "pending", "target": target}

    async def dispatch(self, arguments: list[str]) -> object:
        args = parse_tokens(arguments)
        command = args.pop("command")
        if command == "help":
            return {"help": HELP}
        if command in {"pause", "resume", "step"}:
            async with self.condition:
                if command == "resume":
                    self.paused, self.permits = False, 0
                elif command == "pause":
                    self.paused, self.permits = True, 0
                else:
                    if not self.paused:
                        raise ValueError("step requires paused processing")
                    self.permits += args["count"]
                cid = self.audit(command, args)
                self.condition.notify_all()
            return {"control": cid, "paused": self.paused, "permits": self.permits}
        if command in {"override", "force", "inject"}:
            return self._operation(command, args)
        if command == "cancel":
            op = next((o for o in self.pending if o["id"] == args["id"]), None)
            if op is None:
                raise ValueError("No pending control with that id")
            self.pending.remove(op)
            self.journal.execute("UPDATE controls SET status='cancelled' WHERE id=?", (args["id"],))
            return {"control": self.audit(command, args), "cancelled": args["id"]}
        if command == "requests":
            where = "WHERE session=?" if args["session"] else ""
            params = (args["session"], args["limit"]) if args["session"] else (args["limit"],)
            return self.journal.rows(
                f"SELECT id,created,session,method,path,status,replay_of FROM interactions {where} ORDER BY id DESC LIMIT ?",
                params,
            )
        if command in {"request", "response", "matches"}:
            row = self.journal.public(self.journal.interaction(args["id"]))
            if command == "response":
                return {k: v for k, v in row.items() if k == "status" or k.startswith("response")}
            if command == "matches":
                return row["decision"]
            return row
        if command == "trace":
            self.journal.interaction(args["id"])
            return [
                self.journal.public(r)
                for r in self.journal.rows(
                    "SELECT * FROM events WHERE interaction=? ORDER BY id", (args["id"],)
                )
            ]
        if command in {"sessions", "session"}:
            rows = self.journal.rows(
                "SELECT * FROM sessions"
                + (" WHERE id=?" if command == "session" else " ORDER BY updated DESC"),
                (args["id"],) if command == "session" else (),
            )
            if command == "session" and not rows:
                raise ValueError("Unknown session")
            return [self.journal.public(r) for r in rows]
        if command in {"rules", "rule"}:
            rules = self.runtime.config.rules
            if command == "rule":
                rule = next((r for r in rules if r["id"] == args["id"]), None)
                if rule is None:
                    raise ValueError("Unknown rule")
                return rule
            return rules
        if command in {"sequences", "sequence"}:
            seqs = {
                **self.runtime.config.sequences,
                "@explore": {
                    "steps": [
                        "list available files",
                        "read returned documentation/manifest",
                        "summarize supplied tool results",
                    ]
                },
            }
            if command == "sequence":
                if args["id"] not in seqs:
                    raise ValueError("Unknown sequence")
                return seqs[args["id"]]
            return seqs
        if command == "controls":
            return [
                self.journal.public(r)
                for r in self.journal.rows("SELECT * FROM controls ORDER BY id")
            ]
        if command == "config":
            return self.runtime.config.public()
        if command == "stats":
            counts = self.journal.rows(
                "SELECT COUNT(*) AS total, COALESCE(SUM(status IS NULL),0) AS incomplete, COALESCE(SUM(status>=400),0) AS errors FROM interactions"
            )[0]
            return {
                **counts,
                "sessions": self.journal.rows("SELECT COUNT(*) AS n FROM sessions")[0]["n"],
                "paused": self.paused,
                "permits": self.permits,
                "waiting": [{"interaction": i, "session": s} for i, s in self.waiting],
                "pending_controls": len(self.pending),
            }
        if command == "replay":
            self.audit(command, args)
            return await self.runtime.replay(args["id"], args["session"])
        if command == "compare":
            left, right = [self.journal.interaction(args[k]) for k in ("left", "right")]
            if left["response_body"] is None or right["response_body"] is None:
                raise ValueError("Comparison requires completed interactions")
            a, b = [normalize_response(r["response_body"], args["exact"]) for r in (left, right)]
            return {
                "status_equal": left["status"] == right["status"],
                "request_equal": left["request_body"] == right["request_body"],
                "raw_response_equal": left["response_body"] == right["response_body"],
                "response_equal": left["response_body"] == right["response_body"]
                if args["exact"]
                else a == b,
                "diff": "\n".join(
                    difflib.unified_diff(
                        a.splitlines(),
                        b.splitlines(),
                        fromfile=str(args["left"]),
                        tofile=str(args["right"]),
                    )
                ),
            }
        raise ValueError("Unknown command")


def normalize_response(body: bytes, exact: bool = False) -> str:
    text = body.decode("utf-8", errors="backslashreplace")
    if exact:
        return text

    def clean(value):
        if isinstance(value, dict):
            return {
                k: clean(v)
                for k, v in value.items()
                if k not in {"id", "call_id", "item_id", "created", "created_at", "completed_at"}
            }
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    try:
        obj = (
            [
                {"terminal": "[DONE]"} if line == "data: [DONE]" else json.loads(line[6:])
                for line in text.splitlines()
                if line.startswith("data: ")
            ]
            if text.startswith(("data: ", "event: "))
            else json.loads(text)
        )
        return json.dumps(clean(obj), ensure_ascii=False, sort_keys=True, indent=2)
    except (ValueError, TypeError):
        return text
