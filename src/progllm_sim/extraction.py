"""API text scopes. This module is never used to parse control commands."""

from __future__ import annotations

from dataclasses import dataclass
import re


def is_reminder(message: dict) -> bool:
    text = content_text(message.get("content")).strip()
    return re.fullmatch(r"<(system-reminder|environment_context)>[\s\S]*</\1>", text) is not None


def content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p["text"])
            for p in content
            if isinstance(p, dict)
            and p.get("type") in {"text", "input_text"}
            and isinstance(p.get("text"), str)
        )
    return ""


@dataclass
class Context:
    payload: dict
    raw: bytes
    session: str
    interaction: int
    state: dict

    @property
    def messages(self) -> list[dict]:
        return self.payload.get("messages", [])

    def text(self, scope: str = "last_prompt") -> str:
        if scope == "raw":
            return self.raw.decode("utf-8", errors="replace")
        messages = self.messages
        if scope in {"last_prompt", "last_user", "users"}:
            messages = [m for m in messages if m["role"] == "user"]
            if scope == "last_prompt":
                messages = [m for m in messages if not is_reminder(m)]
        elif scope == "tool_results":
            messages = [m for m in messages if m["role"] in {"tool", "function"}]
        if scope in {"last_prompt", "last_user", "last_message"}:
            messages = messages[-1:]
        return "\n".join(content_text(m.get("content")) for m in messages)

    def variables(self) -> dict[str, str]:
        return {
            "text": self.text(),
            "tool_result": self.text("tool_results"),
            "session": self.session,
            "turn": str(self.state["turn"]),
            "model": self.payload.get("model", "progllm-sim"),
        }
