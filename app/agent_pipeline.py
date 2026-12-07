"""Compatibility entrypoint; prefer app.cli.agent or app.services.chat_service."""

from __future__ import annotations

from app.agent.graph import build_graph
from app.agent.prompts import SYSTEM_PROMPT, build_system_prompt
from app.agent.sources import collect_sources, format_sources
from app.agent.state import AgentState
from app.cli.agent import main
from app.core.config import (
    CHECK_FAITHFULNESS,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MAX_SEARCHES,
)
from app.services.chat_service import answer_question

__all__ = [
    "AgentState",
    "CHECK_FAITHFULNESS",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "MAX_SEARCHES",
    "SYSTEM_PROMPT",
    "answer_question",
    "build_graph",
    "build_system_prompt",
    "collect_sources",
    "format_sources",
    "main",
]

if __name__ == "__main__":
    main()
