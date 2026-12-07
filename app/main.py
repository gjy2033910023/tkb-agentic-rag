"""FastAPI application factory for the TKB agent frontend."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.api.routes import auth, chat, conversations, health
from app.core.config import FRONTEND_DIST
from app.repositories.db import init_db
from app.retrieval.search import get_searcher

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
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


def create_app() -> FastAPI:
    app = FastAPI(
        title="TKB Agentic RAG",
        description="FastAPI backend for the ZWsoft technical knowledge base agent.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health.router, prefix="/api")
    app.include_router(auth.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")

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

    return app


app = create_app()
