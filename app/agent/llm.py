"""Chat-model construction for the agent pipeline."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from app.core.config import DEFAULT_BASE_URL, DEFAULT_MODEL, env_str
from app.core.llm_options import thinking_extra_body


def main_llm_settings() -> tuple[str, str, str]:
    return (
        env_str("MAIN_API_KEY"),
        env_str("MAIN_BASE_URL", DEFAULT_BASE_URL),
        env_str("MAIN_MODEL", DEFAULT_MODEL),
    )


def check_llm_settings() -> tuple[str, str, str]:
    return (
        env_str("CHECK_API_KEY") or env_str("MAIN_API_KEY"),
        env_str("CHECK_BASE_URL") or env_str("MAIN_BASE_URL", DEFAULT_BASE_URL),
        env_str("CHECK_MODEL") or env_str("MAIN_MODEL", DEFAULT_MODEL),
    )


def build_main_llm() -> ChatOpenAI:
    api_key, base_url, model = main_llm_settings()
    if not api_key:
        raise RuntimeError(
            "MAIN_API_KEY is not set. Copy .env.example to .env and fill in the main model API key."
        )
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=60,
        max_retries=2,
        extra_body=thinking_extra_body("MAIN_ENABLE_THINKING"),
    )


def build_check_llm() -> ChatOpenAI:
    api_key, base_url, model = check_llm_settings()
    if not api_key:
        raise RuntimeError(
            "CHECK_API_KEY and MAIN_API_KEY are both empty. Set one of them in .env."
        )
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=60,
        max_retries=2,
        extra_body=thinking_extra_body(
            "CHECK_ENABLE_THINKING",
            "MAIN_ENABLE_THINKING",
        ),
    )
