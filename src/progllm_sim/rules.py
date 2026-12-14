"""Priority-first rules with complete decision traces and session response cursors."""

from __future__ import annotations

import re

from .config import Config
from .extraction import Context
from .matching import Similarity, tokens
from .smart import recognize


class RuleEngine:
    def __init__(self, config: Config):
        self.rules = sorted(config.rules, key=lambda r: -r.get("priority", 0))
        self.similarity = Similarity(
            [r["match"]["fuzzy"] for r in self.rules if "fuzzy" in r["match"]]
        )

    def inspect(self, ctx: Context) -> list[dict]:
        decisions = []
        for rule in self.rules:
            match = rule["match"]
            text = ctx.text(match.get("scope", "last_prompt"))
            sensitive = match.get("case_sensitive", False)
            normalized = text if sensitive else text.casefold()

            def norm(x, sensitive=sensitive):
                return x if sensitive else x.casefold()

            checks = {}
            scores = {}
            if "exact" in match:
                checks["exact"] = normalized == norm(match["exact"])
            if "contains" in match:
                terms = (
                    match["contains"]
                    if isinstance(match["contains"], list)
                    else [match["contains"]]
                )
                checks["contains"] = all(norm(x) in normalized for x in terms)
            if "regex" in match:
                checks["regex"] = (
                    re.search(match["regex"], text, 0 if sensitive else re.I) is not None
                )
            if "tokens" in match:
                terms = match["tokens"] if isinstance(match["tokens"], list) else [match["tokens"]]
                required = set().union(*(tokens(x) for x in terms))
                checks["tokens"] = required <= tokens(text)
                scores["token_coverage"] = (
                    len(required & tokens(text)) / len(required) if required else 1.0
                )
            if "fuzzy" in match:
                scores.update(self.similarity.score(text, match["fuzzy"]))
                checks["fuzzy"] = scores["combined"] >= match.get("threshold", 0.65)
            if "intent" in match:
                intent = recognize(text)
                checks["intent"] = intent["intent"] == match["intent"]
                scores["intent_confidence"] = intent["confidence"]
            cond = rule["conditions"]
            for key, value in cond.items():
                if key == "min_messages":
                    checks[key] = len(ctx.messages) >= value
                elif key == "max_messages":
                    checks[key] = len(ctx.messages) <= value
                elif key == "turn":
                    checks[key] = ctx.state["turn"] == value
                elif key == "roles":
                    checks[key] = set(value) <= {m["role"] for m in ctx.messages}
                elif key == "tool_names":
                    names = {
                        t.get("function", {}).get("name")
                        for t in ctx.payload.get("tools", [])
                        if isinstance(t, dict)
                        and isinstance(t.get("function", {}), dict)
                        and isinstance(t.get("function", {}).get("name"), str)
                    }
                    checks[key] = set(value) <= names
                elif key == "tool_result_contains":
                    checks[key] = value in ctx.text("tool_results")
            decisions.append(
                {
                    "rule": rule["id"],
                    "priority": rule.get("priority", 0),
                    "scope": match.get("scope", "last_prompt"),
                    "matched": all(checks.values()),
                    "checks": checks,
                    "scores": scores,
                }
            )
        return decisions

    def choose(self, ctx: Context, forced: str | None = None) -> tuple[dict | None, list[dict]]:
        trace = self.inspect(ctx)
        rid = forced or next((t["rule"] for t in trace if t["matched"]), None)
        rule = next((r for r in self.rules if r["id"] == rid), None)
        return rule, trace

    def response(self, rule: dict, ctx: Context) -> dict:
        if "response" in rule:
            return rule["response"]
        responses = rule["responses"]
        cursor = ctx.state["cursors"].get(rule["id"], 0)
        repeat = rule.get("repeat", "last")
        if cursor >= len(responses) and repeat == "error":
            return {
                "status": 409,
                "body": {
                    "error": {
                        "message": "Configured response sequence exhausted",
                        "type": "fixture_exhausted",
                    }
                },
            }
        index = cursor % len(responses) if repeat == "cycle" else min(cursor, len(responses) - 1)
        ctx.state["cursors"][rule["id"]] = cursor + 1
        return responses[index]
