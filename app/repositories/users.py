"""User persistence and credential verification."""

from __future__ import annotations

import sqlite3
import time
from typing import Any

from app.core.security import new_salt, password_digest, verify_password
from app.repositories.db import connect


def create_user(username: str, password: str) -> dict[str, Any]:
    salt = new_salt()
    digest = password_digest(password, salt)
    now = int(time.time())
    try:
        with connect() as connection:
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
    with connect() as connection:
        row = connection.execute(
            "SELECT id, username, password_hash, salt FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if row is None:
        return None
    if not verify_password(password, row["salt"], row["password_hash"]):
        return None
    return {"id": row["id"], "username": row["username"]}
