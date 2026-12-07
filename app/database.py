"""SQLite storage for users, login sessions, and chat history."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("APP_DB_PATH") or ROOT / ".data" / "app.db")
SESSION_COOKIE = "tkb_session"
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
_PBKDF2_ITERATIONS = 200_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conversations_user
    ON conversations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL
        REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS conversation_memory (
    conversation_id INTEGER PRIMARY KEY
        REFERENCES conversations(id) ON DELETE CASCADE,
    summary TEXT NOT NULL DEFAULT '',
    turns_json TEXT NOT NULL DEFAULT '[]',
    estimated_tokens INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def init_db() -> None:
    with closing(_connect()) as connection, connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(_SCHEMA)
        connection.execute(
            "DELETE FROM auth_sessions WHERE expires_at <= ?",
            (int(time.time()),),
        )


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _password_digest(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        _PBKDF2_ITERATIONS,
    ).hex()


def create_user(username: str, password: str) -> dict[str, Any]:
    salt = secrets.token_hex(16)
    digest = _password_digest(password, salt)
    now = int(time.time())
    try:
        with closing(_connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO users (username, password_hash, salt, created_at)"
                " VALUES (?, ?, ?, ?)",
                (username, digest, salt, now),
            )
            user_id = int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError("username already exists") from exc
    return {"id": user_id, "username": username}


def authenticate(username: str, password: str) -> dict[str, Any] | None:
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT id, username, password_hash, salt FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if row is None:
        return None
    if not hmac.compare_digest(
        row["password_hash"],
        _password_digest(password, row["salt"]),
    ):
        return None
    return {"id": row["id"], "username": row["username"]}


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at)"
            " VALUES (?, ?, ?, ?)",
            (_token_hash(token), user_id, now, now + SESSION_TTL_SECONDS),
        )
    return token


def get_user_by_token(token: str) -> dict[str, Any] | None:
    token_hash = _token_hash(token)
    now = int(time.time())
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT u.id, u.username, s.expires_at"
            " FROM auth_sessions s JOIN users u ON u.id = s.user_id"
            " WHERE s.token_hash = ?",
            (token_hash,),
        ).fetchone()
        if row is None:
            return None
        if int(row["expires_at"]) <= now:
            with connection:
                connection.execute(
                    "DELETE FROM auth_sessions WHERE token_hash = ?",
                    (token_hash,),
                )
            return None
    return {"id": row["id"], "username": row["username"]}


def delete_session(token: str) -> None:
    with closing(_connect()) as connection, connection:
        connection.execute(
            "DELETE FROM auth_sessions WHERE token_hash = ?",
            (_token_hash(token),),
        )


def list_conversations(user_id: int) -> list[dict[str, Any]]:
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT id, title, created_at, updated_at FROM conversations"
            " WHERE user_id = ? ORDER BY updated_at DESC, id DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def create_conversation(user_id: int, title: str) -> dict[str, Any]:
    now = int(time.time())
    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            "INSERT INTO conversations (user_id, title, created_at, updated_at)"
            " VALUES (?, ?, ?, ?)",
            (user_id, title, now, now),
        )
        conversation_id = int(cursor.lastrowid)
        connection.execute(
            "INSERT INTO conversation_memory"
            " (conversation_id, summary, turns_json, estimated_tokens, updated_at)"
            " VALUES (?, '', '[]', 0, ?)",
            (conversation_id, now),
        )
    return {
        "id": conversation_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
    }


def get_conversation(user_id: int, conversation_id: int) -> dict[str, Any] | None:
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT id, title, created_at, updated_at FROM conversations"
            " WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    return dict(row) if row is not None else None


def delete_conversation(user_id: int, conversation_id: int) -> bool:
    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
    return cursor.rowcount > 0


def list_messages(conversation_id: int) -> list[dict[str, Any]]:
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT id, role, content, created_at FROM messages"
            " WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def add_exchange(conversation_id: int, question: str, answer: str) -> None:
    now = int(time.time())
    with closing(_connect()) as connection, connection:
        connection.executemany(
            "INSERT INTO messages (conversation_id, role, content, created_at)"
            " VALUES (?, ?, ?, ?)",
            [
                (conversation_id, "user", question, now),
                (conversation_id, "assistant", answer, now),
            ],
        )
        connection.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )


def get_conversation_memory(conversation_id: int) -> dict[str, Any] | None:
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT summary, turns_json, estimated_tokens, updated_at"
            " FROM conversation_memory WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
    if row is None:
        return None
    try:
        turns = json.loads(row["turns_json"])
    except (TypeError, json.JSONDecodeError):
        turns = []
    if not isinstance(turns, list):
        turns = []
    return {
        "summary": row["summary"],
        "turns": turns,
        "estimated_tokens": row["estimated_tokens"],
        "updated_at": row["updated_at"],
    }


def save_conversation_memory(
    conversation_id: int,
    memory: dict[str, Any],
) -> None:
    summary = str(memory.get("summary") or "")
    turns = memory.get("turns")
    if not isinstance(turns, list):
        turns = []
    estimated_tokens = int(memory.get("estimated_tokens") or 0)
    now = int(time.time())
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO conversation_memory"
            " (conversation_id, summary, turns_json, estimated_tokens, updated_at)"
            " VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT(conversation_id) DO UPDATE SET"
            " summary = excluded.summary,"
            " turns_json = excluded.turns_json,"
            " estimated_tokens = excluded.estimated_tokens,"
            " updated_at = excluded.updated_at",
            (
                conversation_id,
                summary,
                json.dumps(turns, ensure_ascii=False),
                estimated_tokens,
                now,
            ),
        )
