"""Conversation and message persistence."""

from __future__ import annotations

import time
from typing import Any

from app.repositories.db import connect


def list_conversations(user_id: int) -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT id, title, created_at, updated_at FROM conversations"
            " WHERE user_id = ? ORDER BY updated_at DESC, id DESC",
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def create_conversation(user_id: int, title: str) -> dict[str, Any]:
    now = int(time.time())
    with connect() as connection:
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
    with connect() as connection:
        row = connection.execute(
            "SELECT id, title, created_at, updated_at FROM conversations"
            " WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    return dict(row) if row is not None else None


def delete_conversation(user_id: int, conversation_id: int) -> bool:
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
    return cursor.rowcount > 0


def list_messages(conversation_id: int) -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT id, role, content, created_at FROM messages"
            " WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def add_exchange(conversation_id: int, question: str, answer: str) -> None:
    now = int(time.time())
    with connect() as connection:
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
