"""Faithfulness check and one-shot self-correction for the final answer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

FAITHFULNESS_SYSTEM = """你检测中望软件技术知识库问答是否忠实于检索证据。只输出 JSON。
supported：回答中的事实性陈述是否都能由证据直接支持
hallucinated_spans：不被证据支持的短语
rationale：简短中文说明
不要使用你自己的外部知识，不要输出 Markdown。"""

FAITHFULNESS_USER = """问题：{query}
回答：{answer}

检索证据：
{evidence}

输出 JSON：
{{"supported":true,"hallucinated_spans":[],"rationale":"..."}}
"""

SELF_CORRECT_SYSTEM = """你是中望软件技术知识库问答改写器。上一轮回答含有检索证据不支持的内容。
只根据检索证据重写回答，删除或改写不被支持的句子，不要新增事实，不要编造。
不要添加“来源”章节。只输出 JSON。"""

SELF_CORRECT_USER = """问题：{query}
不被支持的原回答：{answer}
检查意见：{critique}

检索证据：
{evidence}

输出 JSON：
{{"answer":"..."}}
"""

FAITHFULNESS_REFUSAL = (
    "现有检索证据不足以支撑可靠回答。请补充具体产品、版本或问题现象后再试。"
)

EVIDENCE_LIMIT = 6
EVIDENCE_MAX_CHARS = 3000


@dataclass
class FaithfulnessResult:
    supported: bool | None
    hallucinated_spans: list[str] = field(default_factory=list)
    rationale: str = ""
    checked: bool = True
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "supported": self.supported,
            "hallucinated_spans": self.hallucinated_spans,
            "rationale": self.rationale,
            "checked": self.checked,
            "error": self.error,
        }


def _content_text(content: Any) -> str:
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


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("model response does not contain a JSON object")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("model response JSON is not an object")
    return data


def _message_text(message: Any) -> str:
    return _content_text(getattr(message, "content", "")).strip()


def _latest_answer(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) or getattr(message, "type", None) == "ai":
            text = _message_text(message)
            if text:
                return text
    return ""


def _question_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) or getattr(message, "type", None) == "human":
            return _message_text(message)
    return ""


def _score(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _collect_evidence(messages: list[Any]) -> str:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if getattr(message, "name", None) != "search_knowledge":
            continue
        content = message.content
        if not isinstance(content, str):
            continue
        try:
            items = json.loads(content)
        except json.JSONDecodeError:
            continue
        if not isinstance(items, list):
            continue

        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(
                item.get("title") or item.get("title_clean") or "未命名页面"
            ).strip()
            page_id = str(item.get("page_id") or item.get("url") or title)
            if not page_id or page_id in seen:
                continue
            text = str(item.get("answer_text") or "").strip()
            if not text:
                continue
            seen.add(page_id)
            if len(text) > EVIDENCE_MAX_CHARS:
                text = text[:EVIDENCE_MAX_CHARS].rstrip() + "\n...[截断]"
            records.append(
                {
                    "page_id": page_id,
                    "title": title,
                    "text": text,
                    "score": _score(item.get("score")),
                    "order": len(records),
                }
            )

    records.sort(key=lambda item: (-item["score"], item["order"]))
    selected = records[:EVIDENCE_LIMIT]
    return "\n\n".join(
        f"[{index}] {item['title']}\n{item['text']}"
        for index, item in enumerate(selected, start=1)
    )


class FaithfulnessChecker:
    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def check(
        self,
        *,
        query: str,
        answer: str,
        evidence: str,
    ) -> FaithfulnessResult:
        try:
            response = self._llm.invoke(
                [
                    SystemMessage(content=FAITHFULNESS_SYSTEM),
                    HumanMessage(
                        content=FAITHFULNESS_USER.format(
                            query=query,
                            answer=answer,
                            evidence=evidence,
                        )
                    ),
                ]
            )
            data = _parse_json_object(_content_text(response.content))
            supported = data.get("supported")
            if not isinstance(supported, bool):
                raise ValueError("supported must be a boolean")
            spans = data.get("hallucinated_spans") or []
            if not isinstance(spans, list):
                spans = []
            spans = [str(span).strip() for span in spans if str(span).strip()]
            rationale = str(data.get("rationale") or "").strip()
            return FaithfulnessResult(
                supported=supported,
                hallucinated_spans=spans,
                rationale=rationale,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return FaithfulnessResult(
                supported=None,
                rationale="checker_unavailable",
                checked=False,
                error=message[:500],
            )


def _self_correct(
    llm: Any,
    *,
    query: str,
    answer: str,
    critique: str,
    evidence: str,
) -> tuple[str | None, str | None]:
    try:
        response = llm.invoke(
            [
                SystemMessage(content=SELF_CORRECT_SYSTEM),
                HumanMessage(
                    content=SELF_CORRECT_USER.format(
                        query=query,
                        answer=answer,
                        critique=critique or "存在证据不支持的内容",
                        evidence=evidence,
                    )
                ),
            ]
        )
        data = _parse_json_object(_content_text(response.content))
        rewritten = str(data.get("answer") or "").strip()
        if not rewritten:
            raise ValueError("rewritten answer is empty")
        return rewritten, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"[:500]


def check_faithfulness(
    state: dict[str, Any],
    llm: Any,
) -> dict[str, Any]:
    messages = list(state.get("messages") or [])
    answer = _latest_answer(messages)
    if not answer:
        return {
            "faithfulness": {
                "checked": False,
                "supported": None,
                "reason": "no_answer",
                "self_corrected": False,
                "refused": False,
            }
        }

    evidence = _collect_evidence(messages)
    if not evidence:
        return {
            "faithfulness": {
                "checked": False,
                "supported": None,
                "reason": "no_evidence",
                "self_corrected": False,
                "refused": False,
            }
        }

    query = _question_text(messages)
    checker = FaithfulnessChecker(llm)
    first = checker.check(query=query, answer=answer, evidence=evidence)
    if not first.checked:
        return {
            "faithfulness": {
                **first.as_dict(),
                "reason": "checker_unavailable",
                "self_corrected": False,
                "refused": False,
            }
        }
    if first.supported:
        return {
            "faithfulness": {
                **first.as_dict(),
                "reason": "supported",
                "self_corrected": False,
                "refused": False,
            }
        }

    rewritten, correction_error = _self_correct(
        llm,
        query=query,
        answer=answer,
        critique=first.rationale or "；".join(first.hallucinated_spans),
        evidence=evidence,
    )
    if rewritten is None:
        return {
            "messages": [
                AIMessage(
                    content=FAITHFULNESS_REFUSAL,
                    name="check_faithfulness",
                )
            ],
            "faithfulness": {
                **first.as_dict(),
                "reason": "self_correction_failed",
                "self_corrected": False,
                "refused": True,
                "error": correction_error,
            },
        }

    judged = checker.check(query=query, answer=rewritten, evidence=evidence)
    if not judged.checked:
        return {
            "messages": [
                AIMessage(content=rewritten, name="check_faithfulness")
            ],
            "faithfulness": {
                **judged.as_dict(),
                "reason": "recheck_unavailable",
                "self_corrected": True,
                "refused": False,
            },
        }
    if judged.supported:
        return {
            "messages": [
                AIMessage(content=rewritten, name="check_faithfulness")
            ],
            "faithfulness": {
                **judged.as_dict(),
                "reason": "self_corrected",
                "self_corrected": True,
                "refused": False,
            },
        }

    return {
        "messages": [
            AIMessage(
                content=FAITHFULNESS_REFUSAL,
                name="check_faithfulness",
            )
        ],
        "faithfulness": {
            **judged.as_dict(),
            "reason": "unsupported_after_correction",
            "self_corrected": True,
            "refused": True,
        },
    }
