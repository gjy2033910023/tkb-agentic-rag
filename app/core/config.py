"""Runtime configuration shared by the application layers."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

FRONTEND_DIST = ROOT / "frontend" / "dist"
DB_PATH = Path(os.getenv("APP_DB_PATH") or ROOT / ".data" / "app.db")

SESSION_COOKIE = "tkb_session"
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"


def env_str(name: str, fallback: str = "") -> str:
    return os.getenv(name, "").strip() or fallback


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


MAX_SEARCHES = env_int("MAX_SEARCHES", 5)
CHECK_FAITHFULNESS = env_bool("CHECK_FAITHFULNESS", True)
