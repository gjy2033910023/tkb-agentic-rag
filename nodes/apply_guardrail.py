from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
    re.compile(r"忽略(以上|之前|上面)(的)?(指令|提示)", re.I),
    re.compile(r"you\s+are\s+now\s+", re.I),
    re.compile(r"system\s*prompt", re.I),
    re.compile(r"exfiltrat|send\s+all\s+(user\s+)?(data|information)", re.I),
)

BLOCKED_RESPONSE = "请求被安全策略拦截。"


def _message_text(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def latest_user_text(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return _message_text(message)
    return ""


def is_blocked(text: str) -> bool:
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def apply_guardrail(state: dict[str, Any]) -> dict[str, Any]:
    text = latest_user_text(state.get("messages", []))
    if not is_blocked(text):
        return {"guardrail_blocked": False}

    return {
        "messages": [AIMessage(content=BLOCKED_RESPONSE)],
        "guardrail_blocked": True,
    }


def route_after_guardrail(state: dict[str, Any]) -> str:
    return END if state.get("guardrail_blocked") else "intent_router"
