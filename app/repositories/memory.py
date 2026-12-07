"""Conversation-memory persistence."""

from __future__ import annotations

import json
import time
from typing import Any

from app.repositories.db import connect


def get_conversation_memory(conversation_id: int) -> dict[str, Any] | None:
    with connect() as connection:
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
    with connect() as connection:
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
