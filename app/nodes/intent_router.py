from __future__ import annotations

import os
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from llm_options import thinking_extra_body

from .apply_guardrail import latest_user_text

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"

INTENT_SYSTEM_PROMPT = """你是意图分类器，判断用户问题是否与中望软件（ZWsoft）及其产品相关。

相关问题包括：
- ZWCAD、中望CAD、中望CAD机械版、中望CAD建筑版等 CAD 产品
- ZW3D、ZWSIM 等中望软件产品
- 上述产品的安装、激活、授权、功能、操作、报错、图纸、字体、插件和二次开发问题

与这些产品无关的通用知识、闲聊、其他公司或品牌的问题，都属于无关问题。

只输出一个英文单词：RELATED 或 UNRELATED。不要解释。"""


def _setting(name: str, fallback: str) -> str:
    return os.getenv(name, "").strip() or fallback


def _intent_llm_settings() -> tuple[str, str, str]:
    api_key = _setting("INTENT_LLM_API_KEY", os.getenv("MAIN_API_KEY", "").strip())
    base_url = _setting(
        "INTENT_LLM_BASE_URL",
        _setting("MAIN_BASE_URL", DEFAULT_BASE_URL),
    )
    model = _setting("INTENT_LLM_MODEL", _setting("MAIN_MODEL", DEFAULT_MODEL))
    return api_key, base_url, model


def _build_intent_llm() -> ChatOpenAI:
    api_key, base_url, model = _intent_llm_settings()
    if not api_key:
        raise RuntimeError(
            "INTENT_LLM_API_KEY and MAIN_API_KEY are both empty. "
            "Set one of them in .env."
        )
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=30,
        max_retries=1,
        extra_body=thinking_extra_body(
            "INTENT_LLM_ENABLE_THINKING",
            "MAIN_ENABLE_THINKING",
        ),
    )


def _content_text(message: AIMessage | HumanMessage) -> str:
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


def _conversation_context(
    messages: list[Any],
    limit: int = 4,
    max_chars: int = 500,
) -> str:
    lines: list[str] = []
    for message in messages[:-1][-limit:]:
        if isinstance(message, HumanMessage):
            role = "用户"
        elif isinstance(message, AIMessage):
            role = "助手"
        else:
            continue
        text = _content_text(message).strip()
        if text:
            lines.append(f"{role}：{text[:max_chars]}")
    return "\n".join(lines)


def parse_intent_label(text: str) -> bool:
    normalized = re.sub(r"[^A-Za-z]", "", text.upper())
    if normalized.startswith("UNRELATED"):
        return False
    if normalized.startswith("RELATED"):
        return True

    compact = re.sub(r"\s+", "", text)
    if "无关" in compact or "不相关" in compact:
        return False
    if "相关" in compact or "有关" in compact:
        return True

    return True


def classify_intent(
    question: str,
    llm: ChatOpenAI | None = None,
    context: str = "",
) -> bool:
    model = llm or _build_intent_llm()
    content = question
    if context:
        content = f"最近的对话：\n{context}\n\n当前问题：{question}"
    response = model.invoke(
        [
            SystemMessage(content=INTENT_SYSTEM_PROMPT),
            HumanMessage(content=content),
        ]
    )
    if not isinstance(response, AIMessage):
        return True
    return parse_intent_label(_content_text(response))


def intent_router(state: dict[str, Any]) -> dict[str, Any]:
    messages = state.get("messages", [])
    question = latest_user_text(messages).strip()
    if not question:
        return {"intent_related": True}
    return {
        "intent_related": classify_intent(
            question,
            context=_conversation_context(messages),
        )
    }


def route_after_intent(state: dict[str, Any]) -> str:
    return "agent" if state.get("intent_related", True) else "refuse_anwser"
