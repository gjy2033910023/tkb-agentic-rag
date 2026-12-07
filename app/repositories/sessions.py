"""Login-session persistence."""

from __future__ import annotations

import time
from typing import Any

from app.core.config import SESSION_TTL_SECONDS
from app.core.security import new_session_token, token_hash
from app.repositories.db import connect


def create_session(user_id: int) -> str:
    token = new_session_token()
    now = int(time.time())
    with connect() as connection:
        connection.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at)"
            " VALUES (?, ?, ?, ?)",
            (token_hash(token), user_id, now, now + SESSION_TTL_SECONDS),
        )
    return token


def get_user_by_token(token: str) -> dict[str, Any] | None:
    if not token:
        return None
    digest = token_hash(token)
    now = int(time.time())
    with connect() as connection:
        row = connection.execute(
            "SELECT u.id, u.username, s.expires_at"
            " FROM auth_sessions s JOIN users u ON u.id = s.user_id"
            " WHERE s.token_hash = ?",
            (digest,),
        ).fetchone()
        if row is None:
            return None
        if int(row["expires_at"]) <= now:
            connection.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (digest,),
            )
            return None
    return {"id": row["id"], "username": row["username"]}


def delete_session(token: str) -> None:
    if not token:
        return
    with connect() as connection:
        connection.execute(
            "DELETE FROM auth_sessions WHERE token_hash = ?",
            (token_hash(token),),
        )
