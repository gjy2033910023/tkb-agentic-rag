from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

REFUSAL_RESPONSE = "抱歉，我只能回答与中望软件（ZWsoft）产品及技术支持相关的问题。"


def refuse_anwser(state: dict[str, Any]) -> dict[str, Any]:
    return {"messages": [AIMessage(content=REFUSAL_RESPONSE)]}
