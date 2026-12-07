"""Final-answer and source formatting helpers."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage


def message_text(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def final_answer(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = message_text(message)
            if text:
                return text
    return "未能生成回答。"


def _source_key(item: dict[str, Any]) -> str:
    return str(item.get("page_id") or item.get("url") or item.get("title") or "")


def collect_sources(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    for message in messages:
        if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
            continue
        try:
            items = json.loads(message.content)
        except json.JSONDecodeError:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            key = _source_key(item)
            if not key:
                continue
            previous = sources.get(key)
            if previous is None or float(item.get("score") or 0) > float(
                previous.get("score") or 0
            ):
                sources[key] = item
    return sorted(
        sources.values(),
        key=lambda item: float(item.get("score") or 0),
        reverse=True,
    )


def format_sources(sources: list[dict[str, Any]], limit: int = 8) -> str:
    if not sources:
        return ""
    lines = ["", "来源："]
    for item in sources[:limit]:
        title = item.get("title") or item.get("title_clean") or "未命名页面"
        url = item.get("url") or ""
        lines.append(f"- [{title}]({url})" if url else f"- {title}")
    return "\n".join(lines)
