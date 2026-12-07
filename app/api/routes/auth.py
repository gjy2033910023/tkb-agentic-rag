"""Registration, login, logout, and current-user routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.api.dependencies import (
    clear_session_cookie,
    current_user,
    session_token,
    set_session_cookie,
)
from app.api.schemas.auth import Credentials
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register")
def register(payload: Credentials, response: Response) -> dict[str, Any]:
    try:
        user, token = auth_service.register(payload.username, payload.password)
    except auth_service.UsernameTaken as exc:
        raise HTTPException(status_code=409, detail="用户名已存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    set_session_cookie(response, token)
    return {"user": user}


@router.post("/login")
def login(payload: Credentials, response: Response) -> dict[str, Any]:
    result = auth_service.login(payload.username, payload.password)
    if result is None:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    user, token = result
    set_session_cookie(response, token)
    return {"user": user}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    token = session_token(request)
    if token:
        auth_service.logout(token)
    clear_session_cookie(response)
    return {"ok": True}


@router.get("/me")
def me(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    return {"user": user}
