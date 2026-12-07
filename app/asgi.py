"""ASGI entrypoint; equivalent to app.main:app."""

from __future__ import annotations

from app.main import app

__all__ = ["app"]
