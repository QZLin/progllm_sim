"""OpenAI Responses protocol adapter over the API-plane matching runtime."""

from __future__ import annotations

import base64
import copy
import json
import time

from .files import APIError, FileStore, page, pagination
from .responses import encode, error


class ResponsesAdapter:
    def __init__(self, runtime):
        self.runtime = runtime
        self.journal = runtime.journal
        self.files = FileStore(self.journal)

    def get(self, response_id: str) -> dict:
        rows = self.journal.rows("SELECT * FROM api_responses WHERE id=?", (response_id,))
        if not rows:
            raise APIError(f"Unknown stored response: {response_id}", 404)
        return {
            **rows[0],
            **{key: json.loads(rows[0][key]) for key in ("body", "history", "input_items")},
        }

    def reference(self, item_id: str) -> dict:
        for row in self.journal.rows(
            "SELECT body,input_items FROM api_responses ORDER BY rowid DESC"
        ):
            items = json.loads(row["input_items"]) + json.loads(row["body"])["output"]
            match = next((item for item in items if item.get("id") == item_id), None)
            if match:
                return match
        raise APIError(f"Unknown stored item: {item_id}", 404)

    def content(self, value: object) -> str | list[dict]:
        if isinstance(value, str):
            return value
        if not isinstance(value, list):
            raise APIError("Message content must be a string or list of parts")
        parts = []
        for part in value:
            if not isinstance(part, dict):
                raise APIError("Content parts must be objects")
            kind = part.get("type")
            if kind in {"input_text", "output_text"}:
                if not isinstance(part.get("text"), str):
                    raise APIError("Text parts require a text string")
                parts.append({"type": "text", "text": part["text"]})
            elif kind == "input_file":
                if isinstance(part.get("file_id"), str):
                    content = self.files.get(part["file_id"])["content"]
                elif isinstance(part.get("file_data"), str):
                    data = part["file_data"]
                    if data.startswith("data:"):
                        if ";base64," not in data:
                            raise APIError("file_data data URLs must contain base64")
                        data = data.split(";base64,", 1)[1]
                    try:
                        content = base64.b64decode(data, validate=True)
                    except ValueError as exc:
                        raise APIError("Invalid base64 file_data") from exc
                else:
                    raise APIError(
                        "input_file requires file_id or base64 file_data; URLs are not fetched"
                    )
                try:
                    text = content.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise APIError(
                        "Only UTF-8 text attachments can be extracted by the simulator"
                    ) from exc
                parts.append({"type": "text", "text": text})
            elif kind == "input_image":
                parts.append(dict(part))  # Opaque image metadata; no fetch or image inference.
            else:
                raise APIError(f"Unsupported content part: {kind}")
        return parts

    def items(self, value: object, iid: int) -> tuple[list[dict], list[dict]]:
        if isinstance(value, str):
            value = [{"role": "user", "content": value}]
        if not isinstance(value, list):
            raise APIError("input must be a string or a list of items")
        messages, items = [], []
        for index, original in enumerate(value):
            if not isinstance(original, dict):
                raise APIError("input items must be objects")
            item = copy.deepcopy(original)
            kind = item.get("type", "message" if "role" in item else None)
            if kind == "item_reference":
                if not isinstance(item.get("id"), str):
                    raise APIError("item_reference requires id")
                item = copy.deepcopy(self.reference(item["id"]))
                kind = item["type"]
            if kind == "message":
                role = item.get("role")
                if not isinstance(role, str) or role not in {
                    "system",
                    "developer",
                    "user",
                    "assistant",
                }:
                    raise APIError("Invalid Responses message role")
                messages.append({"role": role, "content": self.content(item.get("content"))})
                item.setdefault("type", "message")
                item.setdefault("id", f"msg_input_{iid}_{index}")
                if isinstance(item.get("content"), str):
                    item["content"] = [
                        {
                            "type": "output_text" if role == "assistant" else "input_text",
                            "text": item["content"],
                        }
                    ]
            elif kind == "function_call":
                if not all(
                    isinstance(item.get(key), str) and item[key]
                    for key in ("name", "arguments", "call_id")
                ):
                    raise APIError("function_call requires name, call_id and JSON argument strings")
                try:
                    arguments = json.loads(
                        item["arguments"],
                        parse_constant=lambda value: (_ for _ in ()).throw(
                            ValueError("Nonfinite JSON value")
                        ),
                    )
                except ValueError as exc:
                    raise APIError("Invalid function_call arguments JSON") from exc
                if not isinstance(arguments, dict):
                    raise APIError("function_call arguments must encode an object")
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": item["call_id"],
                                "type": "function",
                                "function": {"name": item["name"], "arguments": item["arguments"]},
                            }
                        ],
                    }
                )
                item.setdefault("id", f"fc_input_{iid}_{index}")
            elif kind == "function_call_output":
                if not isinstance(item.get("call_id"), str) or not item["call_id"]:
                    raise APIError("function_call_output requires call_id")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item["call_id"],
                        "content": self.content(item.get("output")),
                    }
                )
                item.setdefault("id", f"fco_input_{iid}_{index}")
            elif kind == "reasoning":
                # Replay metadata is retained without claiming to decode encrypted reasoning.
                item.setdefault("id", f"rs_input_{iid}_{index}")
            else:
                raise APIError(f"Unsupported Responses input item: {kind}")
            if not isinstance(item.get("id"), str) or not item["id"]:
                raise APIError("Input item id must be a nonempty string")
            items.append(item)
        return messages, items

    def prepare(self, payload: object, iid: int) -> tuple[dict, list[dict], list[dict]]:
        if not isinstance(payload, dict):
            raise APIError("Request body must be a JSON object")
        if not isinstance(payload.get("model"), str) or not payload["model"]:
            raise APIError("model must be a nonempty string")
        for key in ("stream", "store", "background", "parallel_tool_calls"):
            if payload.get(key) is not None and type(payload[key]) is not bool:
                raise APIError(f"{key} must be boolean")
        if payload.get("background"):
            raise APIError(
                "Background Responses are not supported; use synchronous or streaming requests"
            )
        if payload.get("conversation") is not None or payload.get("prompt") is not None:
            raise APIError(
                "Use input and previous_response_id instead of conversation or hosted prompt IDs"
            )
        if payload.get("instructions") is not None and not isinstance(payload["instructions"], str):
            raise APIError("instructions must be a string")
        options = payload.get("stream_options") if payload.get("stream_options") is not None else {}
        if (
            not isinstance(options, dict)
            or type(options.get("include_obfuscation", False)) is not bool
        ):
            raise APIError("Invalid Responses stream_options")
        for key, maximum in (("temperature", 2), ("top_p", 1)):
            if payload.get(key) is not None and (
                type(payload[key]) not in (int, float) or not 0 <= payload[key] <= maximum
            ):
                raise APIError(f"{key} must be a number in 0..{maximum}")
        if payload.get("truncation") is not None and (
            not isinstance(payload["truncation"], str)
            or payload["truncation"] not in {"auto", "disabled"}
        ):
            raise APIError("truncation must be auto or disabled")
        if payload.get("reasoning") is not None and not isinstance(payload["reasoning"], dict):
            raise APIError("reasoning must be an object")
        text = payload.get("text", {})
        if (
            not isinstance(text, dict)
            or not isinstance(text.get("format", {}), dict)
            or text.get("format", {}).get("type", "text") != "text"
        ):
            raise APIError(
                "Only text output format is supported; configure JSON content as a text fixture"
            )
        metadata = payload.get("metadata") if payload.get("metadata") is not None else {}
        if (
            not isinstance(metadata, dict)
            or len(metadata) > 16
            or any(
                not isinstance(k, str) or not isinstance(v, str) or len(k) > 64 or len(v) > 512
                for k, v in metadata.items()
            )
        ):
            raise APIError("metadata must contain up to 16 string pairs (keys <=64, values <=512)")
        if payload.get("max_output_tokens") is not None and (
            type(payload["max_output_tokens"]) is not int or payload["max_output_tokens"] < 1
        ):
            raise APIError("max_output_tokens must be a positive integer")
        tools = payload.get("tools", [])
        if not isinstance(tools, list):
            raise APIError("tools must be a list")
        normalized_tools = []
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise APIError("Only function tools are supported; built-in tools are not executed")
            normalized_tools.append(
                {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
            )
            if tool.get("parameters") is None:
                normalized_tools[-1]["function"]["parameters"] = {
                    "type": "object",
                    "properties": {},
                }
        choice = payload.get("tool_choice", "auto")
        if isinstance(choice, dict):
            if choice.get("type") != "function" or not isinstance(choice.get("name"), str):
                raise APIError("Named tool_choice requires type=function and name")
            choice = {"type": "function", "function": {"name": choice["name"]}}
        previous = payload.get("previous_response_id")
        history, inherited_items = [], []
        if previous is not None:
            if not isinstance(previous, str) or not previous:
                raise APIError("previous_response_id must be a nonempty string")
            parent = self.get(previous)
            history = copy.deepcopy(parent["history"])
            inherited_items = copy.deepcopy(parent["input_items"] + parent["body"]["output"])
        current, current_items = self.items(payload.get("input", []), iid)
        history += current
        if not history:
            raise APIError("Provide input or a stored previous_response_id")
        messages = list(history)
        if payload.get("instructions"):
            messages.insert(0, {"role": "developer", "content": payload["instructions"]})
        normalized = {
            "model": payload.get("model"),
            "messages": messages,
            "tools": normalized_tools,
            "tool_choice": choice,
            "parallel_tool_calls": payload.get("parallel_tool_calls")
            if payload.get("parallel_tool_calls") is not None
            else True,
            "stream": payload.get("stream") or False,
        }
        return normalized, history, inherited_items + current_items

    def convert(self, completion: dict, payload: dict, iid: int) -> dict:
        output = []
        for choice in completion["choices"]:
            message = choice["message"]
            item_status = "incomplete" if choice.get("finish_reason") == "length" else "completed"
            if message.get("content") is not None:
                output.append(
                    {
                        "id": f"msg_sim_{iid}_{len(output)}",
                        "type": "message",
                        "role": "assistant",
                        "status": item_status,
                        "content": [
                            {
                                "type": "output_text",
                                "text": message["content"],
                                "annotations": [],
                                "logprobs": [],
                            }
                        ],
                    }
                )
            for call in message.get("tool_calls", []):
                output.append(
                    {
                        "id": f"fc_sim_{iid}_{len(output)}",
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                        "status": item_status,
                    }
                )
        usage = completion.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        input_tokens = input_tokens if type(input_tokens) is int and input_tokens >= 0 else 0
        output_tokens = output_tokens if type(output_tokens) is int and output_tokens >= 0 else 0
        incomplete = any(
            choice.get("finish_reason") == "length" for choice in completion["choices"]
        )
        return {
            "id": f"resp_sim_{iid}",
            "object": "response",
            "created_at": completion.get("created", int(time.time())),
            "completed_at": int(time.time()),
            "status": "incomplete" if incomplete else "completed",
            "error": None,
            "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
            "instructions": payload.get("instructions"),
            "model": completion["model"],
            "output": output,
            "parallel_tool_calls": payload.get("parallel_tool_calls")
            if payload.get("parallel_tool_calls") is not None
            else True,
            "tools": payload.get("tools", []),
            "tool_choice": payload.get("tool_choice", "auto"),
            "metadata": payload.get("metadata") or {},
            "previous_response_id": payload.get("previous_response_id"),
            "store": payload.get("store") is not False,
            "background": False,
            "max_output_tokens": payload.get("max_output_tokens"),
            "temperature": payload.get("temperature", 1.0),
            "top_p": payload.get("top_p", 1.0),
            "reasoning": payload.get("reasoning"),
            "text": payload.get("text", {"format": {"type": "text"}}),
            "truncation": payload.get("truncation", "disabled"),
            "service_tier": payload.get("service_tier", "default"),
            "usage": {
                "input_tokens": input_tokens,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": output_tokens,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": input_tokens + output_tokens,
            },
        }

    async def process(self, raw: bytes, session: str, iid: int) -> tuple[int, dict, dict, dict]:
        if len(raw) > self.runtime.config.max_body_bytes:
            return (
                413,
                error("Request body exceeds configured limit"),
                {"source": "body_limit", "protocol": "responses"},
                {},
            )
        try:
            payload = json.loads(
                raw,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError("Nonfinite JSON value")
                ),
            )
            normalized, history, items = self.prepare(payload, iid)
        except (APIError, ValueError, UnicodeDecodeError) as exc:
            return (
                getattr(exc, "status", 400),
                error(str(exc)),
                {"source": "validation", "protocol": "responses"},
                {},
            )
        status, completion, decision, options = await self.runtime.process(
            raw, session, iid, payload=normalized
        )
        decision["protocol"] = "responses"
        decision["response_input"] = {
            "items": len(items),
            "previous_response_id": payload.get("previous_response_id"),
            "ignored_types": [item["type"] for item in items if item["type"] == "reasoning"],
        }
        self.journal.event("protocol.adapted", decision["response_input"], iid, session)
        if status >= 400:
            return status, completion, decision, options
        body = self.convert(completion, payload, iid)
        for choice in completion["choices"]:
            history.append(choice["message"])
        if payload.get("store") is not False:
            self.journal.execute(
                "INSERT INTO api_responses VALUES(?,?,?,?,?,?)",
                (
                    body["id"],
                    body["created_at"],
                    session,
                    json.dumps(body, ensure_ascii=False),
                    json.dumps(history, ensure_ascii=False),
                    json.dumps(items, ensure_ascii=False),
                ),
            )
            self.journal.event("response.stored", {"id": body["id"]}, iid, session)
        return status, body, decision, options

    def stream(self, body: dict, chunk_size: int) -> list[bytes]:
        frames = []

        def emit(kind: str, **data):
            event = {"type": kind, "sequence_number": len(frames), **data}
            frames.append(b"event: " + kind.encode() + b"\ndata: " + encode(event) + b"\n\n")

        initial = {
            **body,
            "status": "in_progress",
            "output": [],
            "usage": None,
            "completed_at": None,
        }
        emit("response.created", response=initial)
        emit("response.in_progress", response=initial)
        for index, item in enumerate(body["output"]):
            added = {**item, "status": "in_progress"}
            added["content" if item["type"] == "message" else "arguments"] = (
                [] if item["type"] == "message" else ""
            )
            emit("response.output_item.added", output_index=index, item=added)
            if item["type"] == "message":
                part = item["content"][0]
                location = {"item_id": item["id"], "output_index": index, "content_index": 0}
                emit("response.content_part.added", **location, part={**part, "text": ""})
                for offset in range(0, len(part["text"]), chunk_size):
                    emit(
                        "response.output_text.delta",
                        **location,
                        delta=part["text"][offset : offset + chunk_size],
                        logprobs=[],
                    )
                emit("response.output_text.done", **location, text=part["text"], logprobs=[])
                emit("response.content_part.done", **location, part=part)
            else:
                location = {"item_id": item["id"], "output_index": index}
                for offset in range(0, len(item["arguments"]), chunk_size):
                    emit(
                        "response.function_call_arguments.delta",
                        **location,
                        delta=item["arguments"][offset : offset + chunk_size],
                    )
                emit(
                    "response.function_call_arguments.done", **location, arguments=item["arguments"]
                )
            emit("response.output_item.done", output_index=index, item=item)
        emit(
            "response.incomplete" if body["status"] == "incomplete" else "response.completed",
            response=body,
        )
        return frames

    def wire(self, body: dict, status: int, options: dict) -> tuple[list[bytes], str]:
        streaming = status == 200 and options.get("stream", False)
        frames = (
            self.stream(body, self.runtime.config.stream_chunk_size)
            if streaming
            else [encode(body)]
        )
        if options.get("malformed"):
            frames = [
                b"event: response.completed\ndata: {invalid\n\n" if streaming else b"{invalid"
            ]
        if "truncate" in options:
            remaining, truncated = options["truncate"], []
            for frame in frames:
                truncated.append(frame[:remaining])
                remaining -= len(truncated[-1])
                if remaining <= 0:
                    break
            frames = truncated
        return frames, "text/event-stream" if streaming else "application/json"

    def input_items(self, response_id: str, query) -> dict:
        items = self.get(response_id)["input_items"]
        limit, order, after, before = pagination(query, default=20, maximum=100, before=True)
        if order == "desc":
            items = list(reversed(items))
        return page(items, limit, after, before)
