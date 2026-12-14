"""Validated configuration and eager, local-only fixture loading."""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODES = {"hybrid", "smart", "fixture", "echo"}
SCOPES = {
    "last_prompt",
    "last_user",
    "last_message",
    "users",
    "conversation",
    "tool_results",
    "raw",
}
INTENTS = {"explore", "list", "read", "search", "run", "write"}


def _keys(value: dict, allowed: set[str], context: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown {context} fields: {sorted(unknown)}")


def response_spec(value: Any, root: Path, fixture_stack: tuple[Path, ...] = ()) -> dict:
    if isinstance(value, str):
        return {"content": value}
    _keys(
        value,
        {"content", "template", "fixture", "tool", "tool_calls", "raw", "status", "body"},
        "response",
    )
    value = dict(value)
    if "fixture" in value:
        if len(value) != 1 or not isinstance(value["fixture"], str):
            raise ValueError("fixture must be a sole string field")
        path = root / value["fixture"]
        if path.resolve() in fixture_stack or len(fixture_stack) >= 32:
            raise ValueError("Cyclic or excessively nested fixture reference")
        data = path.read_bytes().decode("utf-8")
        return response_spec(
            json.loads(data) if path.suffix == ".json" else data,
            root,
            (*fixture_stack, path.resolve()),
        )
    if (
        "content" in value
        and value["content"] is not None
        and not isinstance(value["content"], str)
    ):
        raise ValueError("content must be a string or null")
    if "template" in value and not isinstance(value["template"], str):
        raise ValueError("template must be a string")
    if "tool" in value:
        _keys(value["tool"], {"intent", "name", "arguments"}, "tool response")
        if (
            not isinstance(value["tool"].get("intent", "run"), str)
            or value["tool"].get("intent", "run") not in INTENTS
        ):
            raise ValueError("Unknown tool intent")
        if not isinstance(value["tool"].get("arguments", {}), dict):
            raise ValueError("tool arguments must be an object")
        if "name" in value["tool"] and not isinstance(value["tool"]["name"], str):
            raise ValueError("tool name must be a string")
    if "tool_calls" in value and not isinstance(value["tool_calls"], list):
        raise ValueError("tool_calls must be a list")
    if "raw" in value and not isinstance(value["raw"], dict):
        raise ValueError("raw response must be an object")
    if "status" in value:
        if type(value["status"]) is not int or not 400 <= value["status"] <= 599:
            raise ValueError("response status must be 400..599")
        if "body" not in value:
            raise ValueError("status response requires body")
    json.dumps(value, allow_nan=False)
    return value


@dataclass
class Config:
    mode: str = "hybrid"
    model: str = "progllm-sim"
    tool_shell: str = "posix"
    rules: list[dict] = field(default_factory=list)
    sequences: dict[str, dict] = field(default_factory=dict)
    stream_chunk_size: int = 32
    stream_delay: float = 0
    max_body_bytes: int = 2_000_000
    fallback: str = "No configured rule or supported intent matched."

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        if path is None:
            return cls()
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        data = (
            tomllib.loads(text)
            if path.suffix == ".toml"
            else json.loads(text)
            if path.suffix == ".json"
            else yaml.safe_load(text)
        )
        data = {} if data is None else data
        return cls.from_dict(data, path.parent)

    @classmethod
    def from_dict(cls, data: dict, root: Path | None = None) -> Config:
        root = root or Path.cwd()
        _keys(data, set(cls.__dataclass_fields__), "config")
        cfg = cls(**data)
        if not isinstance(cfg.mode, str) or cfg.mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        if not isinstance(cfg.tool_shell, str) or cfg.tool_shell not in {"posix", "powershell"}:
            raise ValueError("tool_shell must be posix or powershell")
        for key in ("stream_chunk_size", "max_body_bytes"):
            if type(getattr(cfg, key)) is not int or getattr(cfg, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(cfg.stream_delay) not in (int, float) or not 0 <= cfg.stream_delay <= 60:
            raise ValueError("stream_delay must be 0..60")
        if not isinstance(cfg.model, str) or not isinstance(cfg.fallback, str):
            raise ValueError("model and fallback must be strings")
        if not isinstance(cfg.rules, list) or not isinstance(cfg.sequences, dict):
            raise ValueError("rules must be a list and sequences an object")
        ids = set()
        for rule in cfg.rules:
            _keys(
                rule,
                {
                    "id",
                    "priority",
                    "match",
                    "conditions",
                    "response",
                    "responses",
                    "sequence",
                    "repeat",
                },
                "rule",
            )
            rid = rule.get("id")
            if not isinstance(rid, str) or not rid or rid in ids:
                raise ValueError("Rules require unique nonempty string ids")
            ids.add(rid)
            if type(rule.get("priority", 0)) is not int:
                raise ValueError("rule priority must be an integer")
            if sum(k in rule for k in ("response", "responses", "sequence")) != 1:
                raise ValueError(f"Rule {rid} requires exactly one response, responses or sequence")
            match = rule.setdefault("match", {})
            _keys(
                match,
                {
                    "scope",
                    "exact",
                    "contains",
                    "regex",
                    "fuzzy",
                    "tokens",
                    "threshold",
                    "case_sensitive",
                    "intent",
                },
                "match",
            )
            if (
                not isinstance(match.get("scope", "last_prompt"), str)
                or match.get("scope", "last_prompt") not in SCOPES
            ):
                raise ValueError("Unknown matching scope")
            for key in ("exact", "regex", "fuzzy", "intent"):
                if key in match and not isinstance(match[key], str):
                    raise ValueError(f"match {key} must be a string")
            if "intent" in match and match["intent"] not in INTENTS:
                raise ValueError("Unknown matching intent")
            for key in ("contains", "tokens"):
                if key in match and not (
                    isinstance(match[key], str)
                    or isinstance(match[key], list)
                    and all(isinstance(x, str) for x in match[key])
                ):
                    raise ValueError(f"match {key} must be a string or list of strings")
            if "regex" in match:
                re.compile(match["regex"])
            if (
                type(match.get("threshold", 0.65)) not in (int, float)
                or not 0 <= match.get("threshold", 0.65) <= 1
            ):
                raise ValueError("threshold must be 0..1")
            if "case_sensitive" in match and type(match["case_sensitive"]) is not bool:
                raise ValueError("case_sensitive must be boolean")
            conditions = rule.setdefault("conditions", {})
            _keys(
                conditions,
                {
                    "min_messages",
                    "max_messages",
                    "turn",
                    "tool_names",
                    "roles",
                    "tool_result_contains",
                },
                "condition",
            )
            for key in ("min_messages", "max_messages", "turn"):
                if key in conditions and (type(conditions[key]) is not int or conditions[key] < 0):
                    raise ValueError(f"condition {key} must be a nonnegative integer")
            for key in ("tool_names", "roles"):
                if key in conditions and not (
                    isinstance(conditions[key], list)
                    and all(isinstance(x, str) for x in conditions[key])
                ):
                    raise ValueError(f"condition {key} must be a string list")
            if "tool_result_contains" in conditions and not isinstance(
                conditions["tool_result_contains"], str
            ):
                raise ValueError("tool_result_contains must be a string")
            if not isinstance(rule.get("repeat", "last"), str) or rule.get(
                "repeat", "last"
            ) not in {"last", "cycle", "error"}:
                raise ValueError("repeat must be last, cycle or error")
            if "response" in rule:
                rule["response"] = response_spec(rule["response"], root)
            if "responses" in rule:
                if not isinstance(rule["responses"], list) or not rule["responses"]:
                    raise ValueError("responses must be a nonempty list")
                rule["responses"] = [response_spec(x, root) for x in rule["responses"]]
        for sid, seq in cfg.sequences.items():
            if not isinstance(sid, str) or not sid:
                raise ValueError("sequence ids must be nonempty strings")
            if sid == "@explore":
                raise ValueError("@explore is reserved for the built-in exploration sequence")
            _keys(seq, {"steps"}, "sequence")
            if not isinstance(seq.get("steps"), list) or not seq["steps"]:
                raise ValueError("sequence requires nonempty steps")
            for step in seq["steps"]:
                _keys(step, {"id", "response", "tool", "on_error", "next"}, "step")
                if ("response" in step) == ("tool" in step):
                    raise ValueError("step needs exactly one response or tool")
                if "response" in step:
                    step["response"] = response_spec(step["response"], root)
                else:
                    response_spec({"tool": step["tool"]}, root)
                for target in (step.get("next"), step.get("on_error")):
                    if target is not None and (
                        type(target) is not int or not 0 <= target < len(seq["steps"])
                    ):
                        raise ValueError("step transitions must be valid zero-based indexes")
        for rule in cfg.rules:
            if "sequence" in rule and (
                not isinstance(rule["sequence"], str) or rule["sequence"] not in cfg.sequences
            ):
                raise ValueError(f"Unknown sequence: {rule['sequence']}")
        return cfg

    def public(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}
