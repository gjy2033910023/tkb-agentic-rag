"""Session-level conversation memory compaction.

Memory consists of an optional running summary and recent raw Q&A turns.
Tier 1 keeps everything raw while the context is small and short.
Tier 2 keeps only the most recent K turns.
Tier 3 replaces the whole memory with an LLM-generated summary.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from llm_options import thinking_extra_body

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"
DEFAULT_MAX_TOKENS = 128000
DEFAULT_K_TURNS = 2

TIER_RAW = 1
TIER_WINDOW = 2
TIER_SUMMARY = 3

SUMMARY_MAX_CHARS = 1500
SUMMARY_INPUT_MAX_CHARS = 60000
SUMMARY_MAX_TOKENS = 1200

SUMMARY_SYSTEM = """你是中望软件技术知识库问答的会话记忆压缩器。
把下面的多轮问答压缩成一段简洁、可以继续对话的中文摘要。要求：
1. 保留用户目标、已确认的产品和版本、关键结论、未解决问题和重要约束；
2. 删除寒暄、重复内容和来源链接；
3. 不要添加摘要中没有的信息，不要编造；
4. 只输出摘要正文，不要标题、代码块或额外解释。"""

SUMMARY_USER = """已有摘要：
{summary}

待压缩对话：
{history}

请输出合并后的会话摘要，不超过 1200 字。"""


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def memory_limits() -> tuple[int, int]:
    return (
        _env_int("MEMORY_MAX_TOKENS", DEFAULT_MAX_TOKENS),
        _env_int("MEMORY_K_TURNS", DEFAULT_K_TURNS),
    )


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text) / 1.5))


def render_memory(summary: str, turns: list[dict[str, str]]) -> str:
    parts: list[str] = []
    if summary:
        parts.append(f"历史摘要：\n{summary}")
    for turn in turns:
        parts.append(
            f"用户：{turn['question']}\n助手：{turn['answer']}"
        )
    return "\n\n".join(parts)


def empty_memory() -> dict[str, Any]:
    return {"summary": "", "turns": [], "estimated_tokens": 0}


def normalize_memory(memory: Any) -> dict[str, Any]:
    if not isinstance(memory, dict):
        return empty_memory()

    summary = str(memory.get("summary") or "").strip()
    turns: list[dict[str, str]] = []
    raw_turns = memory.get("turns")
    if isinstance(raw_turns, list):
        for item in raw_turns:
            if not isinstance(item, dict):
                continue
            question = str(item.get("question") or "").strip()
            answer = str(item.get("answer") or "").strip()
            if question and answer:
                turns.append({"question": question, "answer": answer})
    return {
        "summary": summary,
        "turns": turns,
        "estimated_tokens": estimate_tokens(render_memory(summary, turns)),
    }


def _message_text(content: Any) -> str:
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


def _latest_exchange(messages: list[Any]) -> tuple[str, str]:
    question = ""
    question_index = -1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage):
            question = _message_text(message.content)
            question_index = index
            break
    if not question:
        return "", ""

    for message in reversed(messages[question_index + 1 :]):
        if isinstance(message, AIMessage):
            answer = _message_text(message.content)
            if answer:
                return question, answer
    return question, ""


def _strip_sources(text: str) -> str:
    return text.split("\n来源：", 1)[0].strip()


def build_memory_from_messages(
    messages: list[dict[str, Any]],
    k_turns: int | None = None,
) -> dict[str, Any]:
    """Build a memory window from persisted messages (used for legacy rows)."""
    if k_turns is None:
        _, k_turns = memory_limits()

    turns: list[dict[str, str]] = []
    pending_question = ""
    for message in messages:
        role = str(message.get("role") or "").strip()
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            pending_question = content
        elif role == "assistant" and pending_question:
            turns.append(
                {
                    "question": pending_question,
                    "answer": _strip_sources(content),
                }
            )
            pending_question = ""
    return normalize_memory({"summary": "", "turns": turns[-k_turns:]})


def _memory_llm_settings() -> tuple[str, str, str]:
    def setting(name: str, fallback: str = "") -> str:
        return os.getenv(name, "").strip() or fallback

    api_key = setting("MEMORY_LLM_API_KEY") or setting("MAIN_API_KEY")
    base_url = (
        setting("MEMORY_LLM_BASE_URL")
        or setting("MAIN_BASE_URL", DEFAULT_BASE_URL)
    )
    model = setting("MEMORY_LLM_MODEL") or setting("MAIN_MODEL", DEFAULT_MODEL)
    return api_key, base_url, model


def _build_summary_llm() -> ChatOpenAI:
    api_key, base_url, model = _memory_llm_settings()
    if not api_key:
        raise RuntimeError(
            "MEMORY_LLM_API_KEY and MAIN_API_KEY are both empty. "
            "Set one of them in .env."
        )
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        timeout=60,
        max_retries=1,
        max_tokens=SUMMARY_MAX_TOKENS,
        extra_body=thinking_extra_body(
            "MEMORY_LLM_ENABLE_THINKING",
            "MAIN_ENABLE_THINKING",
        ),
    )


def _summary_input(summary: str, turns: list[dict[str, str]]) -> str:
    header = summary[:SUMMARY_INPUT_MAX_CHARS] if summary else "无"
    selected: list[str] = []
    used = len(header)
    for turn in reversed(turns):
        block = (
            f"用户：{turn['question']}\n助手：{turn['answer']}"
        )
        if selected and used + len(block) > SUMMARY_INPUT_MAX_CHARS:
            break
        selected.append(block[:SUMMARY_INPUT_MAX_CHARS])
        used += len(block)
    selected.reverse()
    history = "\n\n".join(selected) or "无"
    return SUMMARY_USER.format(summary=header, history=history)


def summarize_memory(
    summary: str,
    turns: list[dict[str, str]],
    llm: Any | None = None,
) -> str | None:
    try:
        model = llm or _build_summary_llm()
        response = model.invoke(
            [
                SystemMessage(content=SUMMARY_SYSTEM),
                HumanMessage(content=_summary_input(summary, turns)),
            ]
        )
        text = _message_text(getattr(response, "content", "")).strip()
        if not text:
            return None
        if text.startswith("```"):
            lines = text.splitlines()
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        return text[:SUMMARY_MAX_CHARS] or None
    except Exception as exc:
        logger.warning(
            "Memory summary failed: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None


def _persist_memory(conversation_id: Any, memory: dict[str, Any]) -> None:
    if conversation_id is None:
        return
    try:
        import database

        database.save_conversation_memory(int(conversation_id), memory)
    except Exception as exc:
        logger.warning(
            "Saving conversation memory failed: %s: %s",
            type(exc).__name__,
            exc,
        )


def compact_memory(state: dict[str, Any]) -> dict[str, Any]:
    messages = list(state.get("messages") or [])
    question, answer = _latest_exchange(messages)
    answer = _strip_sources(answer)
    if not question or not answer:
        return {}

    memory = normalize_memory(state.get("memory"))
    summary = memory["summary"]
    turns = list(memory["turns"])
    turns.append({"question": question, "answer": answer})

    max_tokens, k_turns = memory_limits()
    ratio = estimate_tokens(render_memory(summary, turns)) / max_tokens

    if ratio >= 0.8:
        tier = TIER_SUMMARY
        summarized = summarize_memory(summary, turns)
        if summarized is None:
            tier = TIER_WINDOW
            new_summary = summary
            new_turns = turns[-k_turns:]
        else:
            new_summary = summarized
            new_turns = []
    elif ratio >= 0.5 or len(turns) > k_turns:
        tier = TIER_WINDOW
        new_summary = summary
        new_turns = turns[-k_turns:]
    else:
        tier = TIER_RAW
        new_summary = summary
        new_turns = turns

    new_memory = {
        "summary": new_summary,
        "turns": new_turns,
        "estimated_tokens": estimate_tokens(
            render_memory(new_summary, new_turns)
        ),
    }
    _persist_memory(state.get("conversation_id"), new_memory)
    return {"memory": new_memory, "memory_tier": tier}
