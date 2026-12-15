"""SQLite event journal; exact bodies are BLOBs, sensitive headers are redacted."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
import time
from typing import Any


def redact(headers: list[tuple[str, str]]) -> list[list[str]]:
    return [
        [
            k,
            "[REDACTED]"
            if any(
                x in k.lower()
                for x in (
                    "authorization",
                    "cookie",
                    "api-key",
                    "apikey",
                    "api_key",
                    "token",
                    "secret",
                )
            )
            else v,
        ]
        for k, v in headers
    ]


class Journal:
    def __init__(self, path: str = "simulator.sqlite3"):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY, created REAL NOT NULL, session TEXT NOT NULL,
                method TEXT NOT NULL, path TEXT NOT NULL, request_headers TEXT NOT NULL,
                request_body BLOB NOT NULL, status INTEGER, response_headers TEXT,
                response_body BLOB, decision TEXT, replay_of INTEGER
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, created REAL NOT NULL, interaction INTEGER,
                session TEXT, kind TEXT NOT NULL, data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, updated REAL NOT NULL, state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS controls (
                id INTEGER PRIMARY KEY, created REAL NOT NULL, command TEXT NOT NULL,
                args TEXT NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS api_files (
                id TEXT PRIMARY KEY, created INTEGER NOT NULL, filename TEXT NOT NULL,
                purpose TEXT NOT NULL, content BLOB NOT NULL, expires INTEGER
            );
            CREATE TABLE IF NOT EXISTS api_responses (
                id TEXT PRIMARY KEY, created INTEGER NOT NULL, session TEXT NOT NULL,
                body TEXT NOT NULL, history TEXT NOT NULL, input_items TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS events_interaction ON events(interaction);
            CREATE INDEX IF NOT EXISTS interactions_session ON interactions(session);
        """)
        self.db.commit()

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def execute(self, sql: str, args: tuple = ()) -> int:
        with self.lock, self.db:
            return self.db.execute(sql, args).lastrowid or 0

    def rows(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(x) for x in self.db.execute(sql, args).fetchall()]

    def capture(
        self,
        session: str,
        method: str,
        path: str,
        headers: list,
        body: bytes,
        replay_of: int | None = None,
    ) -> int:
        iid = self.execute(
            "INSERT INTO interactions(created,session,method,path,request_headers,request_body,replay_of) VALUES(?,?,?,?,?,?,?)",
            (time.time(), session, method, path, json.dumps(redact(headers)), body, replay_of),
        )
        self.event("request.captured", {"bytes": len(body)}, iid, session)
        return iid

    def complete(self, iid: int, status: int, headers: list, body: bytes, decision: dict) -> None:
        self.execute(
            "UPDATE interactions SET status=?,response_headers=?,response_body=?,decision=? WHERE id=?",
            (
                status,
                json.dumps(redact(headers)),
                body,
                json.dumps(decision, ensure_ascii=False),
                iid,
            ),
        )
        self.event("response.completed", {"status": status, "bytes": len(body)}, iid)

    def event(
        self, kind: str, data: Any, iid: int | None = None, session: str | None = None
    ) -> int:
        return self.execute(
            "INSERT INTO events(created,interaction,session,kind,data) VALUES(?,?,?,?,?)",
            (time.time(), iid, session, kind, json.dumps(data, ensure_ascii=False)),
        )

    def state(self, session: str) -> dict:
        rows = self.rows("SELECT state FROM sessions WHERE id=?", (session,))
        return (
            json.loads(rows[0]["state"]) if rows else {"turn": 0, "cursors": {}, "sequence": None}
        )

    def save_state(self, session: str, state: dict) -> None:
        self.execute(
            "INSERT INTO sessions VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET updated=excluded.updated,state=excluded.state",
            (session, time.time(), json.dumps(state, ensure_ascii=False)),
        )

    def interaction(self, iid: int) -> dict:
        rows = self.rows("SELECT * FROM interactions WHERE id=?", (iid,))
        if not rows:
            raise ValueError(f"Unknown interaction {iid}")
        return rows[0]

    @staticmethod
    def public(row: dict) -> dict:
        result = dict(row)
        for key in ("request_body", "response_body"):
            value = result.get(key)
            if isinstance(value, bytes):
                result[key] = value.decode("utf-8", errors="replace")
                result[key + "_base64"] = base64.b64encode(value).decode()
        for key in ("request_headers", "response_headers", "decision", "state", "args", "data"):
            if isinstance(result.get(key), str):
                result[key] = json.loads(result[key])
        return result
