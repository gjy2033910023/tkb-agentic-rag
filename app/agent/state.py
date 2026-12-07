"""LangGraph state definition for the TKB agent."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    search_count: int
    guardrail_blocked: bool
    intent_related: bool
    faithfulness: dict[str, Any] | None
    conversation_id: int | None
    memory: dict[str, Any] | None
    memory_tier: int | None
