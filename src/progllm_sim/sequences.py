"""Persistent action sequences driven only by agent-supplied tool results."""

from __future__ import annotations

import json
import re
from string import Template

from .config import Config
from .extraction import Context, content_text
from .smart import ToolParser


def failed(result: str) -> bool:
    try:
        obj = json.loads(result)
        if isinstance(obj, dict) and (
            obj.get("is_error") is True
            or obj.get("success") is False
            or obj.get("error")
            or obj.get("exit_code", 0) not in (0, None)
        ):
            return True
    except json.JSONDecodeError:
        pass
    return bool(
        re.search(
            r"(?i)(?:\berror:|\b(?:traceback|permission denied|no such file|command not found)\b)",
            result,
        )
    )


def substitute(value: object, variables: dict) -> object:
    if isinstance(value, str):
        return Template(value).substitute(variables)
    if isinstance(value, list):
        return [substitute(x, variables) for x in value]
    if isinstance(value, dict):
        return {k: substitute(v, variables) for k, v in value.items()}
    return value


class SequenceEngine:
    def __init__(self, config: Config):
        self.config = config

    def start(self, ctx: Context, name: str) -> None:
        ctx.state["sequence"] = {
            "name": name,
            "index": 0,
            "pending": [],
            "result": "",
            "last_tool": None,
        }

    def advance(self, ctx: Context, parser: ToolParser) -> tuple[dict, dict]:
        active = ctx.state["sequence"]
        name = active["name"]
        trace = {"sequence": name, "step": active["index"]}
        if active["pending"]:
            results = {
                m.get("tool_call_id"): content_text(m.get("content"))
                for m in ctx.messages
                if m["role"] == "tool"
            }
            missing = [cid for cid in active["pending"] if cid not in results]
            if missing:
                return {"content": "Awaiting tool results for: " + ", ".join(missing)}, {
                    **trace,
                    "waiting": missing,
                }
            active["result"] = "\n".join(results[cid] for cid in active["pending"])
            active["pending"] = []
            error = failed(active["result"])
            trace["tool_result_failed"] = error
            if name == "@explore":
                if error:
                    ctx.state["sequence"] = None
                    return {
                        "content": "Project exploration stopped because the tool failed:\n"
                        + active["result"][:1200]
                    }, trace
                active["index"] += 1
            else:
                step = self.config.sequences[name]["steps"][active["index"]]
                if error and "on_error" not in step:
                    ctx.state["sequence"] = None
                    return {
                        "content": "Action sequence stopped because the tool failed:\n"
                        + active["result"][:1200]
                    }, trace
                active["index"] = step.get("on_error" if error else "next", active["index"] + 1)
        if name == "@explore":
            return self._explore(ctx, parser, active, trace)
        steps = self.config.sequences[name]["steps"]
        index = active["index"]
        trace["step"] = index
        if index >= len(steps):
            ctx.state["sequence"] = None
            return {"content": "Action sequence complete."}, trace
        step = steps[index]
        variables = {**ctx.variables(), "tool_result": active["result"], "step": str(index)}
        if "tool" in step:
            tool = substitute(step["tool"], variables)
            spec, decision = parser.call(
                ctx, tool.get("intent", "run"), tool.get("arguments", {}), tool.get("name")
            )
            trace["tool"] = decision
        else:
            spec = substitute(step["response"], variables)
            if "template" in spec:
                spec = {**spec, "content": spec["template"]}
                del spec["template"]
            if "tool" in spec:
                tool = spec["tool"]
                spec, decision = parser.call(
                    ctx, tool.get("intent", "run"), tool.get("arguments", {}), tool.get("name")
                )
                trace["tool"] = decision
        calls = spec.get("tool_calls", [])
        if "raw" in spec:
            choices = spec["raw"].get("choices", [])
            calls = [
                c
                for choice in choices
                if isinstance(choices, list)
                and isinstance(choice, dict)
                and isinstance(choice.get("message"), dict)
                and isinstance(choice["message"].get("tool_calls", []), list)
                for c in choice.get("message", {}).get("tool_calls", [])
            ]
        if calls:
            active["pending"] = [c["id"] for c in calls]
            active["last_tool"] = calls[0]["function"]["name"]
        elif "tool" in step or "tool" in step.get("response", {}):
            ctx.state["sequence"] = None
        else:
            active["index"] = step.get("next", index + 1)
            if active["index"] >= len(steps):
                ctx.state["sequence"] = None
        return spec, trace

    def _explore(
        self, ctx: Context, parser: ToolParser, active: dict, trace: dict
    ) -> tuple[dict, dict]:
        index = active["index"]
        trace["step"] = index
        if index == 0:
            spec, decision = parser.call(ctx, "list", {"path": "."})
        elif index == 1:
            result = active["result"]
            # Inspect paths returned by the agent; prefer documentation, then manifests.
            paths = re.findall(
                r"(?i)(?:[\w./-]+/)?(?:README(?:\.[\w-]+)?|pyproject.toml|package.json|Cargo.toml|go.mod)",
                result,
            )
            paths = sorted(set(paths), key=lambda p: ("readme" not in p.casefold(), p.casefold()))
            paths = [p for p in paths if not p.startswith("/") and ".." not in p.split("/")]
            if not paths:
                ctx.state["sequence"] = None
                return {
                    "content": "Project listing received. No documentation or manifest was found:\n"
                    + result[:1600]
                }, trace
            active["path"] = paths[0]
            spec, decision = parser.call(ctx, "read", {"path": paths[0]})
        else:
            ctx.state["sequence"] = None
            return {
                "content": f"Explored the project listing and {active.get('path', 'documentation')}.\n"
                + active["result"][:2000]
            }, trace
        trace["tool"] = decision
        if spec.get("tool_calls"):
            active["pending"] = [c["id"] for c in spec["tool_calls"]]
            active["last_tool"] = spec["tool_calls"][0]["function"]["name"]
        else:
            ctx.state["sequence"] = None
        return spec, trace
