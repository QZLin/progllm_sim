"""Independent API and control ASGI applications, with wire-level capture."""

from __future__ import annotations

import asyncio
import secrets

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .responses import error
from .files import APIError, files_routes
from .responses_api import ResponsesAdapter
from .runtime import Runtime


class CaptureMiddleware:
    def __init__(self, app, runtime: Runtime):
        self.app = app
        self.runtime = runtime

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        parts = []
        while True:
            frame = await receive()
            if frame["type"] == "http.disconnect":
                return
            parts.append(frame.get("body", b""))
            if not frame.get("more_body", False):
                break
        raw = b"".join(parts)
        headers = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in scope["headers"]]
        explicit = next((v for k, v in headers if k.lower() == "x-simulator-session"), None)
        validation = None
        try:
            session = self.runtime.session_id(raw, explicit)
        except ValueError as exc:
            session, validation = "invalid-session", str(exc)
        path = scope.get("raw_path", scope["path"].encode()).decode("latin-1")
        if scope.get("query_string"):
            path += "?" + scope["query_string"].decode("latin-1")
        iid = self.runtime.journal.capture(session, scope["method"], path, headers, raw)
        scope["sim"] = {"raw": raw, "id": iid, "session": session, "decision": {}}
        response_parts = []
        status, response_headers = 500, []
        finished = False
        delivered = False

        async def captured_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await receive()

        async def captured_send(message):
            nonlocal status, response_headers, finished
            if message["type"] == "http.response.start":
                status = message["status"]
                response_headers = [
                    (k.decode("latin-1"), v.decode("latin-1")) for k, v in message["headers"]
                ]
                response_headers += [
                    ("x-simulator-request-id", str(iid)),
                    ("x-simulator-session", session),
                ]
                message = {
                    **message,
                    "headers": [
                        (k.encode("latin-1"), v.encode("latin-1")) for k, v in response_headers
                    ],
                }
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                response_parts.append(body)
                self.runtime.journal.event(
                    "response.chunk",
                    {
                        "bytes": len(body),
                        "index": len(response_parts) - 1,
                        "more": message.get("more_body", False),
                    },
                    iid,
                    session,
                )
            await send(message)
            if message["type"] == "http.response.body":
                finished = not message.get("more_body", False)

        try:
            if validation:
                scope["sim"]["decision"] = {"source": "validation"}
                await JSONResponse(error(validation), status_code=400)(
                    scope, captured_receive, captured_send
                )
            elif len(raw) > self.runtime.config.max_body_bytes:
                scope["sim"]["decision"] = {"source": "body_limit"}
                await JSONResponse(error("Request body exceeds configured limit"), status_code=413)(
                    scope, captured_receive, captured_send
                )
            else:
                await self.app(scope, captured_receive, captured_send)
        finally:
            decision = scope["sim"]["decision"]
            if not finished:
                decision = {**decision, "aborted": True}
                self.runtime.journal.event("response.aborted", {}, iid, session)
            self.runtime.journal.complete(
                iid, status, response_headers, b"".join(response_parts), decision
            )


def create_api(runtime: Runtime | None = None):
    runtime = runtime or Runtime()
    adapter = ResponsesAdapter(runtime)

    async def health(request: Request):
        return JSONResponse({"status": "ok", "service": "progllm-sim"})

    async def api_error(request: Request, exc: HTTPException):
        return JSONResponse(
            error(str(exc.detail)), status_code=exc.status_code, headers=exc.headers
        )

    async def models(request: Request):
        model = {
            "id": runtime.config.model,
            "object": "model",
            "created": 0,
            "owned_by": "simulator",
        }
        if "model_id" in request.path_params:
            if request.path_params["model_id"] != runtime.config.model:
                return JSONResponse(
                    error("Unknown model: " + request.path_params["model_id"]), status_code=404
                )
            return JSONResponse(model)
        return JSONResponse({"object": "list", "data": [model]})

    def deliver(status, frames, media_type, options):
        if status == 200 and options.get("stream"):

            async def chunks():
                for frame in frames:
                    if frame:
                        yield frame
                    if runtime.config.stream_delay:
                        await asyncio.sleep(runtime.config.stream_delay)

            return StreamingResponse(
                chunks(),
                media_type=media_type,
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            )
        return Response(b"".join(frames), status_code=status, media_type=media_type)

    async def completion(request: Request):
        sim = request.scope["sim"]
        status, body, decision, options = await runtime.process(
            sim["raw"], sim["session"], sim["id"]
        )
        sim["decision"] = decision
        frames, media_type = runtime.generator.wire(body, status, options, runtime.config)
        return deliver(status, frames, media_type, options)

    async def responses(request: Request):
        sim = request.scope["sim"]
        status, body, decision, options = await adapter.process(
            sim["raw"], sim["session"], sim["id"]
        )
        sim["decision"] = decision
        frames, media_type = adapter.wire(body, status, options)
        return deliver(status, frames, media_type, options)

    async def response_item(request: Request):
        try:
            response_id = request.path_params["response_id"]
            record = adapter.get(response_id)
            if request.method == "DELETE":
                runtime.journal.execute("DELETE FROM api_responses WHERE id=?", (response_id,))
                runtime.journal.event(
                    "response.deleted", {"id": response_id}, request.scope["sim"]["id"]
                )
                return JSONResponse({"id": response_id, "object": "response", "deleted": True})
            if request.url.path.endswith("/input_items"):
                return JSONResponse(adapter.input_items(response_id, request.query_params))
            if request.url.path.endswith("/cancel"):
                return JSONResponse(
                    error(
                        "Only background responses can be cancelled; this response is already finished"
                    ),
                    status_code=400,
                )
            if request.query_params.get("stream") in {"true", "1"}:
                options = {"stream": True}
                frames, media_type = adapter.wire(record["body"], 200, options)
                return deliver(200, frames, media_type, options)
            return JSONResponse(record["body"])
        except APIError as exc:
            return JSONResponse(error(str(exc)), status_code=exc.status)

    app = Starlette(
        routes=[
            Route("/health", health),
            Route("/v1/models", models),
            Route("/v1/models/{model_id:path}", models),
            Route("/v1/chat/completions", completion, methods=["POST"]),
            Route("/chat/completions", completion, methods=["POST"]),
            Route("/v1/responses", responses, methods=["POST"]),
            Route("/v1/responses/{response_id}/input_items", response_item),
            Route("/v1/responses/{response_id}/cancel", response_item, methods=["POST"]),
            Route("/v1/responses/{response_id}", response_item, methods=["GET", "DELETE"]),
            *files_routes(runtime),
        ],
        exception_handlers={HTTPException: api_error},
    )
    app.state.runtime = runtime
    app.add_middleware(CaptureMiddleware, runtime=runtime)
    return app


def create_control(runtime: Runtime, token: str | None = None):
    async def command(request: Request):
        if token and not secrets.compare_digest(
            request.headers.get("authorization", ""), "Bearer " + token
        ):
            return JSONResponse(error("Invalid control token"), status_code=401)
        try:
            payload = await request.json()
            if not isinstance(payload, dict) or set(payload) != {"arguments"}:
                raise ValueError("Expected an object with only arguments")
            result = await runtime.control.dispatch(payload["arguments"])
            return JSONResponse({"ok": True, "result": result})
        except (ValueError, TypeError) as exc:
            runtime.journal.event("control.rejected", {"reason": str(exc)})
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    app = Starlette(routes=[Route("/commands", command, methods=["POST"])])
    app.state.runtime = runtime
    return app
