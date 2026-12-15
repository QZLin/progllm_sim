"""API orchestration. Control operations enter through the explicit controller only."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re

from .config import Config
from .extraction import Context, content_text, is_reminder
from .journal import Journal
from .responses import ResponseGenerator, error
from .rules import RuleEngine
from .sequences import SequenceEngine, failed
from .smart import ToolParser, recognize


def validate_payload(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise ValueError("model must be a nonempty string")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    for message in messages:
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or message.get("role")
            not in {
                "system",
                "developer",
                "user",
                "assistant",
                "tool",
                "function",
            }
        ):
            raise ValueError("Invalid message role")
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError("Message content must be string, parts, or null")
        if isinstance(content, list) and any(
            not isinstance(p, dict) or not isinstance(p.get("type"), str) for p in content
        ):
            raise ValueError("Content parts require a type")
        if message["role"] == "tool" and not isinstance(message.get("tool_call_id"), str):
            raise ValueError("Tool messages require tool_call_id")
    if not isinstance(payload.get("tools", []), list):
        raise ValueError("tools must be a list")
    for key in ("stream", "parallel_tool_calls"):
        if key in payload and type(payload[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if payload.get("n", 1) != 1 or type(payload.get("n", 1)) is not int:
        raise ValueError("Only n=1 is supported")
    options = payload.get("stream_options", {})
    if not isinstance(options, dict) or type(options.get("include_usage", False)) is not bool:
        raise ValueError("Invalid stream_options")
    choice = payload.get("tool_choice", "auto")
    if isinstance(choice, dict):
        if (
            choice.get("type") != "function"
            or not isinstance(choice.get("function"), dict)
            or not isinstance(choice["function"].get("name"), str)
        ):
            raise ValueError("Invalid named tool_choice")
    elif not isinstance(choice, str) or choice not in {"auto", "none", "required"}:
        raise ValueError("Invalid tool_choice")
    return payload


class Runtime:
    def __init__(self, config: Config | None = None, journal: Journal | None = None):
        self.config = config or Config()
        self.journal = journal or Journal()
        self.rules = RuleEngine(self.config)
        self.sequences = SequenceEngine(self.config)
        self.generator = ResponseGenerator()
        self.session_locks: dict[str, asyncio.Lock] = {}
        from .control import Controller

        self.control = Controller(self)

    def session_id(self, raw: bytes, explicit: str | None = None) -> str:
        if explicit is not None:
            if not explicit or len(explicit) > 200:
                raise ValueError("x-simulator-session must be 1..200 characters")
            return explicit
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict) and "messages" not in payload:
                previous = payload.get("previous_response_id")
                if isinstance(previous, str):
                    rows = self.journal.rows(
                        "SELECT session FROM api_responses WHERE id=?", (previous,)
                    )
                    if rows:
                        return rows[0]["session"]
                source = payload.get("input", [])
                if isinstance(source, str):
                    root = {"role": "user", "content": source}
                else:
                    root = (
                        next(
                            (
                                item
                                for item in source
                                if isinstance(item, dict) and item.get("role") == "user"
                            ),
                            {},
                        )
                        if isinstance(source, list)
                        else {}
                    )
            else:
                root = next(
                    (
                        m
                        for m in payload.get("messages", [])
                        if isinstance(m, dict) and m.get("role") == "user"
                    ),
                    {},
                )
            seed = json.dumps(
                [payload.get("model"), root], sort_keys=True, ensure_ascii=False
            ).encode()
        except (ValueError, TypeError, AttributeError):
            seed = raw
        return "auto-" + hashlib.sha256(seed).hexdigest()[:24]

    async def process(
        self, raw: bytes, session: str, iid: int, *, payload: dict | None = None
    ) -> tuple[int, dict, dict, dict]:
        if len(raw) > self.config.max_body_bytes:
            return 413, error("Request body exceeds configured limit"), {"source": "body_limit"}, {}
        try:
            payload = validate_payload(
                payload
                if payload is not None
                else json.loads(
                    raw,
                    parse_constant=lambda x: (_ for _ in ()).throw(
                        ValueError("Nonfinite JSON value")
                    ),
                )
            )
        except (ValueError, UnicodeDecodeError) as exc:
            return 400, error(str(exc)), {"source": "validation"}, {}
        # Admission occurs before session locking so waiting requests can be observed and stepped.
        await self.control.admit(iid, session)
        lock = self.session_locks.setdefault(session, asyncio.Lock())
        async with lock:
            operation = self.control.consume(iid, session)
            faults = operation.get("fault", {})
            if faults.get("delay"):
                await asyncio.sleep(faults["delay"])
            if "status" in faults:
                return (
                    faults["status"],
                    error(faults.get("message", "Injected HTTP error"), "injected_error"),
                    {"source": "control", "controls": operation["ids"]},
                    faults,
                )
            state = copy.deepcopy(self.journal.state(session))
            state["turn"] += 1
            ctx = Context(payload, raw, session, iid, state)
            decision = {"mode": self.config.mode, "controls": operation.get("ids", [])}
            decision["extraction"] = {
                "prompt_scope": "last_prompt",
                "ignored_reminder_indexes": [
                    i
                    for i, message in enumerate(ctx.messages)
                    if message["role"] == "user" and is_reminder(message)
                ],
            }
            parser = ToolParser(payload, shell=self.config.tool_shell)
            forced = operation.get("rule")
            rule, trace = self.rules.choose(ctx, forced)
            decision["rules"] = trace
            try:
                if "override" in operation:
                    spec = operation["override"]
                    decision["source"] = "override"
                elif forced:
                    if "sequence" in rule:
                        self.sequences.start(ctx, rule["sequence"])
                        spec, detail = self.sequences.advance(ctx, parser)
                        decision["sequence"] = detail
                    else:
                        spec = self.rules.response(rule, ctx)
                    decision.update(source="rule", selected_rule=rule["id"], forced=True)
                elif self.config.mode == "echo":
                    spec = {"content": ctx.text("last_user")}
                    decision["source"] = "echo"
                elif state.get("sequence"):
                    spec, detail = self.sequences.advance(ctx, parser)
                    decision.update(source="sequence", sequence=detail)
                elif rule and self.config.mode in {"hybrid", "fixture"}:
                    if "sequence" in rule:
                        self.sequences.start(ctx, rule["sequence"])
                        spec, detail = self.sequences.advance(ctx, parser)
                        decision["sequence"] = detail
                    else:
                        spec = self.rules.response(rule, ctx)
                    decision.update(source="rule", selected_rule=rule["id"])
                elif self.config.mode == "fixture":
                    spec = {"status": 422, "body": error("No fixture rule matched", "fixture_miss")}
                    decision["source"] = "fixture_miss"
                else:
                    decision["source"] = "smart"
                    spec = self.smart_response(ctx, parser, decision)
                status, body, detail = self.generator.completion(spec, ctx, parser)
                if detail:
                    decision["tool"] = detail
                if status < 400:
                    self.journal.save_state(session, state)
                self.journal.event("matching.decided", decision, iid, session)
                return (
                    status,
                    body,
                    decision,
                    {
                        **faults,
                        "stream": payload.get("stream", False),
                        "include_usage": payload.get("stream_options", {}).get(
                            "include_usage", False
                        ),
                    },
                )
            except (ValueError, KeyError, TypeError) as exc:
                decision.update(source="generation_error", reason=str(exc))
                self.journal.event("matching.decided", decision, iid, session)
                return 400, error(str(exc)), decision, {}

    def smart_response(self, ctx: Context, parser: ToolParser, decision: dict) -> dict:
        if ctx.messages[-1]["role"] in {"tool", "function"}:
            result = content_text(ctx.messages[-1].get("content"))
            decision["tool_result"] = {"failed": failed(result)}
            return {
                "content": (
                    "Tool reported a failure:\n" if failed(result) else "Tool result received:\n"
                )
                + result[:2000]
            }
        intent = recognize(ctx.text())
        decision["intent"] = intent
        if intent["intent"] == "explore":
            self.sequences.start(ctx, "@explore")
            spec, detail = self.sequences.advance(ctx, parser)
            decision["sequence"] = detail
            return spec
        if intent["intent"]:
            spec, detail = parser.call(ctx, intent["intent"])
            decision["tool"] = detail
            return spec
        choice = ctx.payload.get("tool_choice")
        explicit = [
            t.name
            for t in parser.tools
            if re.search(r"(?<!\w)" + re.escape(t.name) + r"(?!\w)", ctx.text(), re.IGNORECASE)
        ]
        name = (
            choice["function"]["name"]
            if isinstance(choice, dict)
            else explicit[0]
            if len(explicit) == 1
            else None
        )
        if name:
            spec, detail = parser.call(ctx, "run", name=name)
            decision.update(
                intent={"intent": "explicit_tool", "confidence": 1.0, "evidence": name}, tool=detail
            )
            return spec
        return {"content": self.config.fallback}

    async def replay(self, iid: int, session: str | None = None) -> dict:
        row = self.journal.interaction(iid)
        path = row["path"].split("?")[0]
        if path not in {"/v1/chat/completions", "/chat/completions", "/v1/responses"}:
            raise ValueError("Only captured Chat Completion or Responses requests can be replayed")
        session = (
            self.session_id(row["request_body"], session)
            if session is not None
            else f"replay-{iid}-{self.journal.rows('SELECT COUNT(*) AS n FROM interactions')[0]['n'] + 1}"
        )
        new_id = self.journal.capture(
            session,
            "POST",
            row["path"],
            json.loads(row["request_headers"]),
            row["request_body"],
            iid,
        )
        if path == "/v1/responses":
            from .responses_api import ResponsesAdapter

            adapter = ResponsesAdapter(self)
            status, body, decision, options = await adapter.process(
                row["request_body"], session, new_id
            )
            frames, media_type = adapter.wire(body, status, options)
        else:
            status, body, decision, options = await self.process(
                row["request_body"], session, new_id
            )
            frames, media_type = self.generator.wire(body, status, options, self.config)
        wire = b"".join(frames)
        self.journal.complete(
            new_id,
            status,
            [
                (
                    "content-type",
                    media_type,
                )
            ],
            wire,
            decision,
        )
        return {"interaction": new_id, "session": session, "status": status, "replay_of": iid}
