from __future__ import annotations

import argparse
import json
import os
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from nodes.apply_guardrail import apply_guardrail, route_after_guardrail
from nodes.intent_router import intent_router, route_after_intent
from nodes.refuse_anwser import refuse_anwser
from tools.search_query import search_knowledge

load_dotenv()

MAX_SEARCHES = int(os.getenv("MAX_SEARCHES", "5"))


def build_system_prompt(max_searches: int = MAX_SEARCHES) -> str:
    return f"""你是中望软件技术知识库（TKB）的问答助手。

工作方式：
1. 先判断用户问题是否需要检索。需要事实、操作步骤、报错处理、功能说明时，调用 search_knowledge。
2. search_knowledge 使用 BM25 + 向量混合检索并经 cross-encoder 精排；query 必填，用自然语言或关键词，不要照搬整段对话。
3. top_k 默认 5，非必填；product 非必填，但在用户明确提到产品时填写，例如 ZWCAD、中望CAD、ZWCAD机械版、ZW3D、ZWSIM。
4. doc_type 暂不生效，不需要使用。
5. 每次检索后评估结果是否足够回答问题。不足时换关键词再次检索；足够时停止检索并回答。
6. 最多检索 {max_searches} 轮，达到上限后必须基于已有资料直接回答。
7. 只使用检索结果中的事实，不要编造。资料不足时明确说明缺少什么。
8. 用中文回答，给出可执行、清晰的答案；不要在正文里单独列出“来源”章节，程序会自动附上来源标题和 URL。
"""


SYSTEM_PROMPT = build_system_prompt(MAX_SEARCHES)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    search_count: int
    guardrail_blocked: bool
    intent_related: bool


def _build_llm() -> ChatOpenAI:
    api_key = os.getenv("QWEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "QWEN_API_KEY is not set. Copy .env.example to .env and fill in the Qwen API key."
        )
    return ChatOpenAI(
        model=os.getenv("QWEN_MODEL", "qwen-plus"),
        api_key=api_key,
        base_url=os.getenv(
            "QWEN_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        temperature=0,
        timeout=60,
        max_retries=2,
    )


def build_graph(max_searches: int = MAX_SEARCHES):
    llm = _build_llm()
    llm_with_tools = llm.bind_tools([search_knowledge])
    tool_node = ToolNode([search_knowledge])

    def agent_node(state: AgentState) -> dict[str, Any]:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def tools_node(state: AgentState) -> dict[str, Any]:
        result = tool_node.invoke({"messages": state["messages"]})
        return {
            "messages": result["messages"],
            "search_count": state.get("search_count", 0) + 1,
        }

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return END
        if state.get("search_count", 0) >= max_searches:
            return "force_answer"
        return "tools"

    def force_answer_node(state: AgentState) -> dict[str, Any]:
        note = HumanMessage(
            content=(
                f"检索轮次已达到 {max_searches} 轮上限。"
                "请直接基于上面已经获得的检索结果回答用户问题；"
                "如果资料不足，请明确说明，不要再调用工具。"
            )
        )
        response = llm.invoke([*state["messages"], note])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("apply_guardrail", apply_guardrail)
    builder.add_node("intent_router", intent_router)
    builder.add_node("refuse_anwser", refuse_anwser)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("force_answer", force_answer_node)
    builder.set_entry_point("apply_guardrail")
    builder.add_conditional_edges(
        "apply_guardrail",
        route_after_guardrail,
        {"intent_router": "intent_router", END: END},
    )
    builder.add_conditional_edges(
        "intent_router",
        route_after_intent,
        {"agent": "agent", "refuse_anwser": "refuse_anwser"},
    )
    builder.add_edge("refuse_anwser", END)
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "force_answer": "force_answer", END: END},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("force_answer", END)
    return builder.compile()


def _message_text(message: AnyMessage) -> str:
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


def _final_answer(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _message_text(message)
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


def answer_question(question: str, max_searches: int = MAX_SEARCHES) -> str:
    graph = build_graph(max_searches=max_searches)
    result = graph.invoke(
        {
            "messages": [
                SystemMessage(content=build_system_prompt(max_searches)),
                HumanMessage(content=question),
            ],
            "search_count": 0,
            "guardrail_blocked": False,
            "intent_related": True,
        },
        config={"recursion_limit": max(20, max_searches * 3 + 10)},
    )
    messages = result["messages"]
    return _final_answer(messages) + format_sources(collect_sources(messages))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal LangGraph Agentic RAG over the ZWsoft TKB."
    )
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument(
        "--max-searches",
        type=int,
        default=MAX_SEARCHES,
        help=f"Maximum search rounds (default: {MAX_SEARCHES})",
    )
    args = parser.parse_args()

    question = (args.question or input("问题：")).strip()
    if not question:
        parser.error("question is empty")

    print(answer_question(question, max_searches=max(1, args.max_searches)))


if __name__ == "__main__":
    main()
