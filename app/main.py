"""FastAPI backend for the TKB agent frontend."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

from .agent_pipeline import answer_question  # noqa: E402
from .tools.search_query import get_searcher  # noqa: E402

logger = logging.getLogger("uvicorn.error")

FRONTEND_DIST = ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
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


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    max_searches: int | None = Field(default=None, ge=1, le=20)
    check_faithfulness: bool | None = None


class ChatResponse(BaseModel):
    answer: str
    elapsed_seconds: float


app = FastAPI(
    title="TKB Agentic RAG",
    description="FastAPI backend for the ZWsoft technical knowledge base agent.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")

    max_searches = payload.max_searches or int(os.getenv("MAX_SEARCHES", "5"))
    started = time.monotonic()
    try:
        answer = await run_in_threadpool(
            answer_question,
            question,
            max_searches=max_searches,
            enable_faithfulness_check=payload.check_faithfulness,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc

    return ChatResponse(
        answer=answer,
        elapsed_seconds=round(time.monotonic() - started, 3),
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
