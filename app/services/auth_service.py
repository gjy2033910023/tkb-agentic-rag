"""Authentication business logic."""

from __future__ import annotations

from typing import Any

from app.repositories import sessions, users


class UsernameTaken(Exception):
    pass


def _clean_username(raw: str) -> str:
    username = raw.strip()
    if not username or any(char.isspace() for char in username):
        raise ValueError("用户名不能包含空白字符")
    return username


def register(username: str, password: str) -> tuple[dict[str, Any], str]:
    username = _clean_username(username)
    if len(password) < 6:
        raise ValueError("密码至少 6 位")
    try:
        user = users.create_user(username, password)
    except ValueError as exc:
        raise UsernameTaken from exc
    token = sessions.create_session(user["id"])
    return user, token


def login(username: str, password: str) -> tuple[dict[str, Any], str] | None:
    user = users.authenticate(username.strip(), password)
    if user is None:
        return None
    token = sessions.create_session(user["id"])
    return user, token


def logout(token: str) -> None:
    sessions.delete_session(token)


def user_from_token(token: str) -> dict[str, Any] | None:
    return sessions.get_user_by_token(token)
