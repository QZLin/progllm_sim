"""OpenAI Chat Completions and SSE wire-format generation."""

from __future__ import annotations

import json
import time
from string import Template

from .extraction import Context
from .config import Config
from .smart import ToolParser


def encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def error(message: str, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


class ResponseGenerator:
    def wire(
        self, body: dict, status: int, options: dict, config: Config
    ) -> tuple[list[bytes], str]:
        streaming = status == 200 and options.get("stream", False)
        frames = (
            self.stream(body, config.stream_chunk_size, options.get("include_usage", False))
            if streaming
            else [encode(body)]
        )
        if options.get("malformed"):
            frames = [b"data: {invalid\n\n" if streaming else b"{invalid"]
        if "truncate" in options:
            remaining = options["truncate"]
            truncated = []
            for frame in frames:
                truncated.append(frame[:remaining])
                remaining -= len(truncated[-1])
                if remaining <= 0:
                    break
            frames = truncated
        return frames, "text/event-stream" if streaming else "application/json"

    def completion(self, spec: dict, ctx: Context, parser: ToolParser) -> tuple[int, dict, dict]:
        detail = {}
        if "status" in spec:
            return spec["status"], spec["body"], detail
        if "raw" in spec:
            body = spec["raw"]
            if (
                not isinstance(body.get("id"), str)
                or type(body.get("created")) is not int
                or not isinstance(body.get("model"), str)
                or body.get("object") != "chat.completion"
                or not isinstance(body.get("choices"), list)
                or not body["choices"]
            ):
                raise ValueError(
                    "raw fixture requires id, created, model, object=chat.completion and nonempty choices"
                )
            for choice in body["choices"]:
                if (
                    not isinstance(choice, dict)
                    or type(choice.get("index")) is not int
                    or not isinstance(choice.get("message"), dict)
                    or choice["message"].get("role") != "assistant"
                ):
                    raise ValueError("Invalid raw fixture choice or assistant message")
                message = choice["message"]
                if message.get("content") is not None and not isinstance(message["content"], str):
                    raise ValueError("Invalid raw fixture content")
                self.validate_choice(message.get("tool_calls"), ctx, parser)
            return 200, body, detail
        if "tool" in spec:
            tool = spec["tool"]
            spec, detail = parser.call(
                ctx, tool.get("intent", "run"), tool.get("arguments", {}), tool.get("name")
            )
        content = spec.get("content", "")
        if "template" in spec:
            content = Template(spec["template"]).substitute(ctx.variables())
        message = {"role": "assistant", "content": content}
        calls = spec.get("tool_calls")
        self.validate_choice(calls, ctx, parser)
        if calls:
            message["tool_calls"] = calls
        # Token counts are deterministic approximations, not a tokenizer claim.
        prompt_tokens = max(1, len(ctx.raw.decode("utf-8", errors="replace")) // 4)
        completion_tokens = max(1, len(encode(message).decode()) // 4)
        return (
            200,
            {
                "id": f"chatcmpl-sim-{ctx.interaction}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": ctx.payload.get("model", "progllm-sim"),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if calls else "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
            detail,
        )

    @staticmethod
    def validate_choice(calls: list | None, ctx: Context, parser: ToolParser) -> None:
        if calls is not None and not isinstance(calls, list):
            raise ValueError("tool_calls must be a list")
        choice = ctx.payload.get("tool_choice")
        if calls:
            parser.validate_calls(calls)
            if choice == "none":
                raise ValueError("Configured response violates tool_choice=none")
            if isinstance(choice, dict) and any(
                c["function"]["name"] != choice["function"]["name"] for c in calls
            ):
                raise ValueError("Configured response violates named tool_choice")
            if ctx.payload.get("parallel_tool_calls") is False and len(calls) > 1:
                raise ValueError("Configured response violates parallel_tool_calls=false")
        elif choice == "required" or isinstance(choice, dict):
            raise ValueError("Cannot satisfy the required tool choice with validated arguments")

    def stream(self, completion: dict, chunk_size: int, include_usage: bool = False) -> list[bytes]:
        base = {k: completion[k] for k in ("id", "created", "model")}
        base["object"] = "chat.completion.chunk"
        frames = []

        def emit(index: int, delta: dict, finish: str | None = None) -> None:
            frames.append(
                b"data: "
                + encode(
                    {
                        **base,
                        "choices": [
                            {
                                "index": index,
                                "delta": delta,
                                "finish_reason": finish,
                                "logprobs": None,
                            }
                        ],
                    }
                )
                + b"\n\n"
            )

        for choice in completion["choices"]:
            index = choice.get("index", 0)
            message = choice["message"]
            emit(index, {"role": "assistant", "content": ""})
            content = message.get("content")
            if content:
                for offset in range(0, len(content), chunk_size):
                    emit(index, {"content": content[offset : offset + chunk_size]})
            for tool_index, call in enumerate(message.get("tool_calls", [])):
                emit(
                    index,
                    {
                        "tool_calls": [
                            {
                                "index": tool_index,
                                "id": call["id"],
                                "type": "function",
                                "function": {"name": call["function"]["name"], "arguments": ""},
                            }
                        ]
                    },
                )
                arguments = call["function"]["arguments"]
                for offset in range(0, len(arguments), chunk_size):
                    emit(
                        index,
                        {
                            "tool_calls": [
                                {
                                    "index": tool_index,
                                    "function": {
                                        "arguments": arguments[offset : offset + chunk_size]
                                    },
                                }
                            ]
                        },
                    )
            emit(index, {}, choice.get("finish_reason", "stop"))
        if include_usage:
            frames.append(
                b"data: "
                + encode({**base, "choices": [], "usage": completion.get("usage", {})})
                + b"\n\n"
            )
        frames.append(b"data: [DONE]\n\n")
        return frames
