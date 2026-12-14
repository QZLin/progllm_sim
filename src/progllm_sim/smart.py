"""Lightweight intent recognition and schema-aware tool-call construction.

No execution, model, remote schema resolution, or nondeterministic inference.
"""

from __future__ import annotations

import json
import math
import re
import shlex
from dataclasses import dataclass
from typing import Any

from jsonschema import validators
from jsonschema.exceptions import SchemaError

from .extraction import Context

VOCABULARY = {
    "explore": ("explore", "overview", "inspect project", "understand project", "探索", "浏览项目"),
    "list": ("list", "directory", "ls", "files", "列出"),
    "read": ("read", "show", "cat", "open", "读取"),
    "search": ("search", "find", "grep", "look for", "搜索"),
    "run": ("run", "execute", "test", "pytest", "运行"),
    "write": ("write", "create", "save", "写入"),
}
TOOL_WORDS = {
    "list": ("list", "directory", "tree", "ls", "glob"),
    "read": ("read", "cat", "open"),
    "search": ("search", "grep", "find"),
    "run": ("exec", "command", "shell", "terminal", "bash", "run"),
    "write": ("write", "create", "save", "edit"),
}
ALIASES = {
    "command": ("command", "cmd", "shell_command", "script"),
    "path": (
        "path",
        "file_path",
        "filepath",
        "filename",
        "file",
        "directory",
        "dir",
        "target_path",
    ),
    "pattern": ("pattern", "query", "search_term", "regex", "search"),
    "content": ("content", "text", "contents", "data"),
    "cwd": ("cwd", "working_directory", "workdir"),
}


def recognize(text: str) -> dict:
    low = text.casefold()
    hits = []
    for intent, phrases in VOCABULARY.items():
        matched = [
            p
            for p in phrases
            if (re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", low) if p.isascii() else p in low)
        ]
        if matched:
            hits.append(
                {
                    "intent": intent,
                    "score": round(min(0.98, 0.7 + 0.08 * len(matched)), 2),
                    "evidence": matched,
                }
            )
    # Exploration is a deliberate multi-action request. The remaining intents follow text order.
    hits.sort(key=lambda h: (h["intent"] != "explore", min(low.find(x) for x in h["evidence"])))
    return {
        "intent": hits[0]["intent"] if hits else None,
        "confidence": hits[0]["score"] if hits else 0.0,
        "candidates": hits,
    }


def has_remote_ref(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            k in {"$ref", "$dynamicRef", "$recursiveRef"}
            and (not isinstance(v, str) or not v.startswith("#"))
            or has_remote_ref(v)
            for k, v in value.items()
        )
    return isinstance(value, list) and any(has_remote_ref(x) for x in value)


def convert(value: Any, schema: Any, root: dict | None = None, depth: int = 0) -> Any:
    """Coerce explicit values without inventing missing required arguments."""
    if not isinstance(schema, dict) or depth > 20:
        return value
    root = root or schema
    if "$ref" in schema:
        target = root
        try:
            for part in schema["$ref"][2:].split("/"):
                target = target[part.replace("~1", "/").replace("~0", "~")]
            return convert(value, target, root, depth + 1)
        except (KeyError, TypeError):
            return value
    for option in schema.get("anyOf", schema.get("oneOf", [])):
        candidate = convert(value, option, root, depth + 1)
        if validators.validator_for(root)(root).evolve(schema=option).is_valid(candidate):
            return candidate
    kind = schema.get("type")
    if isinstance(kind, list):
        for choice in kind:
            candidate = convert(value, {**schema, "type": choice}, root, depth + 1)
            if (
                validators.validator_for(root)(root)
                .evolve(schema={**schema, "type": choice})
                .is_valid(candidate)
            ):
                return candidate
        return value
    if isinstance(value, str):
        try:
            if kind == "integer" and re.fullmatch(r"[-+]?\d+", value):
                return int(value)
            if kind == "number":
                number = float(value)
                return number if math.isfinite(number) else value
            if kind == "boolean" and value.casefold() in {"true", "false", "yes", "no", "1", "0"}:
                return value.casefold() in {"true", "yes", "1"}
            if kind == "null" and value == "null":
                return None
            if kind in {"array", "object"}:
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    if kind == "array":
                        value = [x.strip() for x in value.split(",")]
        except (ValueError, OverflowError):
            pass
    if kind == "object" and isinstance(value, dict):
        return {
            k: convert(v, schema.get("properties", {}).get(k, {}), root, depth + 1)
            for k, v in value.items()
        }
    if kind == "array" and isinstance(value, list):
        return [convert(x, schema.get("items", {}), root, depth + 1) for x in value]
    return value


def shell_command(intent: str, arguments: dict, shell: str) -> str | None:
    """Generate commands for the agent's target shell; never execute them."""
    path = arguments.get("path", ".")
    pattern = arguments.get("pattern")
    if not isinstance(path, str) or pattern is not None and not isinstance(pattern, str):
        raise ValueError("Shell paths and patterns must be strings")
    if shell == "powershell":
        quoted_path = "'" + path.replace("'", "''") + "'"
        if intent == "list":
            return "Get-ChildItem -Force -LiteralPath " + quoted_path
        if intent == "read" and arguments.get("path"):
            return "Get-Content -Raw -LiteralPath " + quoted_path
        if intent == "search" and pattern:
            quoted_pattern = "'" + pattern.replace("'", "''") + "'"
            return (
                "Get-ChildItem -Recurse -File -LiteralPath "
                + quoted_path
                + " | Select-String -SimpleMatch -Pattern "
                + quoted_pattern
            )
    elif shell == "posix":
        if intent == "list":
            return "ls -la -- " + shlex.quote(path)
        if intent == "read" and arguments.get("path"):
            return "cat -- " + shlex.quote(path)
        if intent == "search" and pattern:
            return "rg -- " + shlex.quote(pattern) + " " + shlex.quote(path)
    else:
        raise ValueError("Unknown target shell")
    return None


@dataclass
class Tool:
    name: str
    description: str
    schema: dict


class ToolParser:
    def __init__(self, payload: dict, shell: str = "posix"):
        self.payload = payload
        self.shell = shell
        self.tools: list[Tool] = []
        self.rejected: list[dict] = []
        seen = set()
        duplicates = set()
        for item in payload.get("tools", []):
            try:
                if not isinstance(item, dict) or item.get("type") != "function":
                    raise ValueError("Only function tools are supported")
                fn = item["function"]
                name = fn["name"]
                if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{1,128}", name):
                    raise ValueError("Invalid function name")
                if name in seen:
                    duplicates.add(name)
                    raise ValueError("Duplicate function name")
                seen.add(name)
                schema = fn.get("parameters", {"type": "object", "properties": {}})
                if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                    raise ValueError("Function parameters must be an object schema")
                if has_remote_ref(schema):
                    raise ValueError("External JSON Schema references are disabled")
                validators.validator_for(schema).check_schema(schema)
                self.tools.append(Tool(name, str(fn.get("description", "")), schema))
            except (KeyError, TypeError, ValueError, SchemaError) as exc:
                self.rejected.append(
                    {
                        "tool": item.get("function", {}).get("name")
                        if isinstance(item, dict) and isinstance(item.get("function"), dict)
                        else None,
                        "reason": str(exc)[:300],
                    }
                )
        self.tools = [t for t in self.tools if t.name not in duplicates]

    def select(self, intent: str, text: str, name: str | None = None) -> tuple[Tool | None, dict]:
        choice = self.payload.get("tool_choice", "auto")
        if choice == "none":
            return None, {"reason": "tool_choice_none", "candidates": [], "rejected": self.rejected}
        forced = choice.get("function", {}).get("name") if isinstance(choice, dict) else None
        name = forced or name
        candidates = []
        for tool in self.tools:
            if name and tool.name != name:
                continue
            low = tool.name.casefold()
            words = TOOL_WORDS.get(intent, ())
            score = sum(4 for w in words if w in low)
            score += sum(
                1
                for w in words
                if re.search(r"\b" + re.escape(w) + r"\b", tool.description.casefold())
            )
            props = tool.schema.get("properties", {})
            if intent in {"list", "read", "write"} and score > 0:
                score += 2 if any(x in props for x in ALIASES["path"]) else 0
            if intent == "search":
                score += 3 if any(x in props for x in ALIASES["pattern"]) else 0
            if intent == "run":
                score += 3 if any(x in props for x in ALIASES["command"]) else 0
            if (
                intent == "list"
                and not any(x in props for x in ALIASES["path"])
                and not any(w in low for w in ("directory", "tree", "files", "glob"))
            ):
                score = 0
            if intent == "read" and any(w in low for w in ("image", "audio", "video")):
                score = 0
            if re.search(r"(?<!\w)" + re.escape(tool.name) + r"(?!\w)", text, re.I):
                score += 20
            if name:
                score += 100
            candidates.append({"name": tool.name, "score": score})
        candidates.sort(key=lambda c: (-c["score"], c["name"]))
        decision = {"candidates": candidates, "rejected": self.rejected}
        if not candidates or candidates[0]["score"] <= 0:
            return None, {**decision, "reason": "no_suitable_tool", "confidence": 0}
        if len(candidates) > 1 and candidates[0]["score"] == candidates[1]["score"]:
            return None, {**decision, "reason": "ambiguous_tools", "confidence": 0}
        selected = next(t for t in self.tools if t.name == candidates[0]["name"])
        return selected, {
            **decision,
            "selected": selected.name,
            "confidence": round(min(1, candidates[0]["score"] / 12), 3),
        }

    def arguments(self, tool: Tool, intent: str, text: str, supplied: dict) -> dict:
        values: dict = {}
        # JSON object arguments and strict key=value expressions override inferred values.
        start = text.find("{")
        if start >= 0:
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[start:])
                if isinstance(obj, dict):
                    values.update(obj)
            except json.JSONDecodeError:
                pass
        for match in re.finditer(
            r"\b([\w]+)\s*=\s*(\"[^\"]*\"|'[^']*'|\[[^\]]*\]|\{[^}]*\}|[^\s]+)", text
        ):
            values[match[1]] = match[2].strip("\"'")
        quoted = [
            next(part for part in match if part)
            for match in re.findall(r'`([^`]+)`|"([^"]+)"|\'([^\']+)\'', text)
        ]
        path = re.search(
            r"(?:[A-Za-z]:[\\/]|\\\\)[^\s`\"']+|(?:[\w.-]+/)+[\w./-]+|\b[\w.-]+\.(?:md|txt|py|json|toml|yaml|yml|js|ts|rs|go|lock)\b",
            text,
        )
        quoted_path = next(
            (q for q in quoted if "/" in q or "\\" in q or re.search(r"\.[\w]+$", q)), None
        )
        inferred: dict = {}
        if quoted_path or path:
            inferred["path"] = quoted_path or path[0]
        if intent == "list":
            inferred.setdefault("path", quoted[0] if quoted else ".")
            if "glob" in (tool.name + " " + tool.description).casefold():
                inferred["pattern"] = "**/*"
        if intent == "search" and quoted:
            inferred["pattern"] = quoted[0]
            inferred.setdefault("path", ".")
        if intent == "run":
            match = re.search(r"(?:run|execute|运行)\s+(.+?)(?:\s+\w+\s*=|$)", text, re.I)
            if match:
                inferred["command"] = match[1].strip().strip("`\"'")
            elif "pytest" in text.casefold():
                inferred["command"] = "pytest"
        if intent == "write" and len(quoted) >= 2:
            inferred["content"] = quoted[-1]
        props = tool.schema.get("properties", {})
        output = {}
        merged = {**inferred, **values, **supplied}
        for key, value in merged.items():
            target = (
                key
                if key in props
                else next(
                    (p for group in ALIASES.values() if key in group for p in props if p in group),
                    None,
                )
            )
            if target:
                output[target] = value
            elif tool.schema.get("additionalProperties", True) is not False and key in {
                **values,
                **supplied,
            }:
                output[key] = value
        for key, schema in props.items():
            if key not in output and isinstance(schema, dict) and "default" in schema:
                output[key] = schema["default"]
        return convert(output, tool.schema)

    def call(
        self, ctx: Context, intent: str, arguments: dict | None = None, name: str | None = None
    ) -> tuple[dict, dict]:
        tool, decision = self.select(intent, ctx.text(), name)
        # Shell tools can serve read/list/search if a dedicated tool is unavailable.
        if (
            tool is None
            and decision.get("reason") == "no_suitable_tool"
            and intent in {"list", "read", "search"}
        ):
            tool, shell_decision = self.select("run", "", name)
            decision["fallback"] = shell_decision
            if tool:
                decision.update(
                    selected=tool.name,
                    confidence=shell_decision["confidence"],
                    reason="shell_fallback",
                )
                supplied = dict(arguments or {})
                provisional = self.arguments(
                    Tool("", "", {"type": "object", "properties": {"path": {}, "pattern": {}}}),
                    intent,
                    ctx.text(),
                    supplied,
                )
                command = shell_command(intent, provisional, self.shell)
                if command is not None:
                    supplied["command"] = command
                arguments = supplied
            elif shell_decision.get("reason") == "ambiguous_tools":
                decision["reason"] = "ambiguous_tools"
        if tool is None:
            return {
                "content": "Cannot select a tool: "
                + decision.get("reason", "unknown")
                + ". Supply an explicit tool name or a suitable schema."
            }, decision
        try:
            args = self.arguments(tool, intent, ctx.text(), arguments or {})
            errors = sorted(
                validators.validator_for(tool.schema)(tool.schema).iter_errors(args),
                key=lambda e: str(list(e.path)),
            )
        except Exception as exc:
            return {"content": f"Cannot validate tool schema: {type(exc).__name__}."}, {
                **decision,
                "reason": "invalid_schema_reference",
            }
        if errors:
            messages = [e.message for e in errors]
            return {"content": "Cannot call " + tool.name + ": " + "; ".join(messages)}, {
                **decision,
                "reason": "invalid_arguments",
                "errors": messages,
                "arguments": args,
            }
        return {
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{ctx.interaction}_0",
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
                    },
                }
            ],
        }, {**decision, "arguments": args}

    def validate_calls(self, calls: list) -> None:
        ids = set()
        for call in calls:
            if (
                not isinstance(call, dict)
                or call.get("type") != "function"
                or not isinstance(call.get("id"), str)
                or call["id"] in ids
            ):
                raise ValueError("Invalid or duplicate tool call id")
            ids.add(call["id"])
            fn = call.get("function", {})
            if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
                raise ValueError("Tool call function requires a name and JSON argument string")
            tool = next((t for t in self.tools if t.name == fn.get("name")), None)
            if tool is None:
                raise ValueError("Tool call references an unavailable or invalid tool")
            try:
                args = json.loads(fn["arguments"])
                validators.validator_for(tool.schema)(tool.schema).validate(args)
            except Exception as exc:
                raise ValueError("Invalid tool call arguments: " + str(exc)[:200]) from exc
