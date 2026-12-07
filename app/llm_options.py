"""Shared options for OpenAI-compatible chat models."""

from __future__ import annotations

import os

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def thinking_extra_body(*names: str) -> dict[str, bool] | None:
    """Return an OpenAI-compatible extra_body for Qwen thinking mode.

    The first non-empty environment variable wins. Empty means "do not send
    the parameter", which keeps other OpenAI-compatible providers working.
    """

    raw = ""
    for name in names:
        raw = os.getenv(name, "").strip()
        if raw:
            break
    if not raw:
        return None

    value = raw.lower()
    if value in _TRUE_VALUES:
        return {"enable_thinking": True}
    if value in _FALSE_VALUES:
        return {"enable_thinking": False}
    raise ValueError(f"{names[0]} must be true or false, got {raw!r}")
