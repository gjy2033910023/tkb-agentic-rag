"""FastAPI backend for the TKB agent frontend."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from . import database  # noqa: E402
from .agent_pipeline import answer_question  # noqa: E402
from .nodes.compact_memory import build_memory_from_messages  # noqa: E402
from .tools.search_query import get_searcher  # noqa: E402

logger = logging.getLogger("uvicorn.error")

FRONTEND_DIST = ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    database.init_db()
    started = time.monotonic()
    try:
        searcher = await run_in_threadpool(get_searcher)
        await run_in_threadpool(lambda: searcher.search("预热查询", top_k=1))
        logger.info(
            "Retrieval warm-up complete in %.1fs",
            time.monotonic() - started,
        )
    except Exception as exc:
        logger.warning(
            "Retrieval warm-up skipped: %s: %s",
            type(exc).__name__,
            exc,
        )
    yield


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    conversation_id: int | None = Field(default=None, ge=1)
    max_searches: int | None = Field(default=None, ge=1, le=20)
    check_faithfulness: bool | None = None


class ChatResponse(BaseModel):
    answer: str
    elapsed_seconds: float
    conversation_id: int
    title: str


def _clean_username(raw: str) -> str:
    username = raw.strip()
    if not username or any(char.isspace() for char in username):
        raise HTTPException(status_code=400, detail="用户名不能包含空白字符")
    return username


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        database.SESSION_COOKIE,
        token,
        max_age=database.SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


def current_user(request: Request) -> dict[str, Any]:
    token = request.cookies.get(database.SESSION_COOKIE, "")
    user = database.get_user_by_token(token) if token else None
    if user is None:
        raise HTTPException(status_code=401, detail="请先登录")
    return user


def _conversation_title(question: str, limit: int = 40) -> str:
    text = " ".join(question.split())
    if not text:
        return "新会话"
    return text if len(text) <= limit else text[:limit] + "…"


app = FastAPI(
    title="TKB Agentic RAG",
    description="FastAPI backend for the ZWsoft technical knowledge base agent.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/auth/register")
def register(payload: Credentials, response: Response) -> dict[str, Any]:
    username = _clean_username(payload.username)
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="密码至少 6 位")
    try:
        user = database.create_user(username, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="用户名已存在") from exc
    token = database.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"user": user}


@app.post("/api/auth/login")
def login(payload: Credentials, response: Response) -> dict[str, Any]:
    user = database.authenticate(payload.username.strip(), payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token = database.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"user": user}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    token = request.cookies.get(database.SESSION_COOKIE, "")
    if token:
        database.delete_session(token)
    response.delete_cookie(database.SESSION_COOKIE, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
def me(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    return {"user": user}


@app.get("/api/conversations")
def list_conversations(
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    return {"conversations": database.list_conversations(user["id"])}


@app.get("/api/conversations/{conversation_id}")
def get_conversation(
    conversation_id: int,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    conversation = database.get_conversation(user["id"], conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "conversation": conversation,
        "messages": database.list_messages(conversation_id),
    }


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, bool]:
    if not database.delete_conversation(user["id"], conversation_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


@app.post("/api/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    user: dict[str, Any] = Depends(current_user),
) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")

    created = False
    if payload.conversation_id is not None:
        conversation = database.get_conversation(
            user["id"],
            payload.conversation_id,
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="会话不存在")
    else:
        conversation = database.create_conversation(
            user["id"],
            _conversation_title(question),
        )
        created = True

    memory = database.get_conversation_memory(conversation["id"])
    if memory is None:
        memory = build_memory_from_messages(
            database.list_messages(conversation["id"])
        )

    max_searches = payload.max_searches or int(os.getenv("MAX_SEARCHES", "5"))
    started = time.monotonic()
    try:
        answer = answer_question(
            question,
            max_searches=max_searches,
            enable_faithfulness_check=payload.check_faithfulness,
            memory=memory,
            conversation_id=conversation["id"],
        )
        database.add_exchange(conversation["id"], question, answer)
    except Exception as exc:
        if created:
            database.delete_conversation(user["id"], conversation["id"])
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc

    return ChatResponse(
        answer=answer,
        elapsed_seconds=round(time.monotonic() - started, 3),
        conversation_id=conversation["id"],
        title=conversation["title"],
    )


if FRONTEND_DIST.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=FRONTEND_DIST, html=True),
        name="frontend",
    )
else:

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "message": "TKB agent backend is running.",
            "docs": "/docs",
            "frontend": "Run `npm run build` in frontend/ to serve the UI here.",
        }
