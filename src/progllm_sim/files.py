"""OpenAI Files endpoints backed by exact SQLite BLOBs, with no tool execution."""

from __future__ import annotations

import json
import time
from urllib.parse import quote

from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .journal import Journal
from .responses import error

PURPOSES = {"assistants", "batch", "fine-tune", "vision", "user_data", "evals"}


class APIError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def pagination(
    query, *, default: int, maximum: int, before: bool = False
) -> tuple[int, str, str | None, str | None]:
    try:
        limit = int(query.get("limit", str(default)))
    except ValueError as exc:
        raise APIError("limit must be an integer") from exc
    if not 1 <= limit <= maximum:
        raise APIError(f"limit must be 1..{maximum}")
    order = query.get("order", "desc")
    if order not in {"asc", "desc"}:
        raise APIError("order must be asc or desc")
    after_id, before_id = query.get("after"), query.get("before") if before else None
    if after_id and before_id:
        raise APIError("after and before cannot be used together")
    return limit, order, after_id, before_id


def page(
    items: list[dict], limit: int, after: str | None = None, before: str | None = None
) -> dict:
    cursor = after or before
    if cursor:
        index = next((i for i, item in enumerate(items) if item["id"] == cursor), None)
        if index is None:
            raise APIError("Unknown pagination cursor")
        items = items[index + 1 :] if after else items[:index]
    selected = items[:limit]
    return {
        "object": "list",
        "data": selected,
        "has_more": len(items) > limit,
        "first_id": selected[0]["id"] if selected else None,
        "last_id": selected[-1]["id"] if selected else None,
    }


class FileStore:
    def __init__(self, journal: Journal):
        self.journal = journal

    def get(self, file_id: str) -> dict:
        rows = self.journal.rows(
            "SELECT * FROM api_files WHERE id=? AND (expires IS NULL OR expires>?)",
            (file_id, int(time.time())),
        )
        if not rows:
            raise APIError(f"Unknown file: {file_id}", 404)
        return rows[0]

    @staticmethod
    def public(row: dict) -> dict:
        return {
            "id": row["id"],
            "object": "file",
            "bytes": len(row["content"]),
            "created_at": row["created"],
            "filename": row["filename"],
            "purpose": row["purpose"],
            "status": "processed",
            "status_details": None,
            "expires_at": row["expires"],
        }

    def create(
        self, iid: int, filename: str, purpose: str, content: bytes, expires: int | None
    ) -> dict:
        file_id = f"file-sim-{iid}"
        self.journal.execute(
            "INSERT INTO api_files VALUES(?,?,?,?,?,?)",
            (file_id, int(time.time()), filename, purpose, content, expires),
        )
        self.journal.event(
            "file.created", {"id": file_id, "bytes": len(content), "purpose": purpose}, iid
        )
        return self.public(self.get(file_id))


def files_routes(runtime) -> list[Route]:
    store = FileStore(runtime.journal)

    async def collection(request: Request):
        try:
            if request.method == "GET":
                limit, order, after, _ = pagination(
                    request.query_params, default=10000, maximum=10000
                )
                purpose = request.query_params.get("purpose")
                rows = runtime.journal.rows(
                    "SELECT * FROM api_files WHERE (expires IS NULL OR expires>?) ORDER BY created,rowid",
                    (int(time.time()),),
                )
                if purpose:
                    rows = [r for r in rows if r["purpose"] == purpose]
                if order == "desc":
                    rows.reverse()
                return JSONResponse(page([store.public(r) for r in rows], limit, after))
            if (
                not request.headers.get("content-type", "")
                .lower()
                .startswith("multipart/form-data")
            ):
                raise APIError("File uploads require multipart/form-data")
            async with request.form(
                max_files=1, max_fields=5, max_part_size=runtime.config.max_body_bytes
            ) as form:
                upload, purpose = form.get("file"), form.get("purpose")
                if (
                    not isinstance(upload, UploadFile)
                    or not isinstance(purpose, str)
                    or purpose not in PURPOSES
                ):
                    raise APIError(
                        "Provide one file and a supported purpose: " + ", ".join(sorted(PURPOSES))
                    )
                if len(form.getlist("file")) != 1 or len(form.getlist("purpose")) != 1:
                    raise APIError("file and purpose must occur exactly once")
                filename = upload.filename
                if not filename or len(filename) > 1024 or "\0" in filename:
                    raise APIError("file must have a valid filename")
                seconds = 2592000 if purpose == "batch" else None
                if "expires_after" in form:
                    try:
                        expiry = json.loads(form["expires_after"])
                    except (ValueError, TypeError) as exc:
                        raise APIError("expires_after must be a JSON object") from exc
                    if (
                        not isinstance(expiry, dict)
                        or expiry.get("anchor") != "created_at"
                        or type(expiry.get("seconds")) is not int
                        or not 3600 <= expiry["seconds"] <= 2592000
                    ):
                        raise APIError(
                            "expires_after requires anchor=created_at and seconds=3600..2592000"
                        )
                    seconds = expiry["seconds"]
                elif "expires_after[anchor]" in form or "expires_after[seconds]" in form:
                    try:
                        seconds = int(form["expires_after[seconds]"])
                    except (KeyError, ValueError, TypeError) as exc:
                        raise APIError("Invalid expires_after seconds") from exc
                    if (
                        form.get("expires_after[anchor]") != "created_at"
                        or not 3600 <= seconds <= 2592000
                    ):
                        raise APIError(
                            "expires_after requires anchor=created_at and seconds=3600..2592000"
                        )
                expires = int(time.time()) + seconds if seconds is not None else None
                content = await upload.read()
                return JSONResponse(
                    store.create(request.scope["sim"]["id"], filename, purpose, content, expires)
                )
        except APIError as exc:
            return JSONResponse(error(str(exc)), status_code=exc.status)
        except (HTTPException, ValueError) as exc:
            return JSONResponse(error(str(exc)), status_code=400)

    async def item(request: Request):
        try:
            row = store.get(request.path_params["file_id"])
            if request.method == "DELETE":
                runtime.journal.execute("DELETE FROM api_files WHERE id=?", (row["id"],))
                runtime.journal.event("file.deleted", {"id": row["id"]}, request.scope["sim"]["id"])
                return JSONResponse({"id": row["id"], "object": "file", "deleted": True})
            return JSONResponse(store.public(row))
        except APIError as exc:
            return JSONResponse(error(str(exc)), status_code=exc.status)

    async def content(request: Request):
        try:
            row = store.get(request.path_params["file_id"])
            return Response(
                row["content"],
                media_type="application/octet-stream",
                headers={
                    "content-disposition": "attachment; filename*=UTF-8''"
                    + quote(row["filename"], safe="")
                },
            )
        except APIError as exc:
            return JSONResponse(error(str(exc)), status_code=exc.status)

    return [
        Route("/v1/files", collection, methods=["GET", "POST"]),
        Route("/v1/files/{file_id}/content", content),
        Route("/v1/files/{file_id}", item, methods=["GET", "DELETE"]),
    ]
