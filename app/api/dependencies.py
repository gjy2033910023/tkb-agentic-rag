"""Shared FastAPI dependencies for auth and cookies."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Request, Response

from app.core.config import SESSION_COOKIE, SESSION_TTL_SECONDS
from app.services import auth_service


def session_token(request: Request) -> str:
    return request.cookies.get(SESSION_COOKIE, "")


def current_user(request: Request) -> dict[str, Any]:
    token = session_token(request)
    user = auth_service.user_from_token(token) if token else None
    if user is None:
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/")
