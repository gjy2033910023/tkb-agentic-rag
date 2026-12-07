"""LangGraph assembly for the TKB agent."""

from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.llm import build_check_llm, build_main_llm
from app.agent.nodes.apply_guardrail import apply_guardrail, route_after_guardrail
from app.agent.nodes.check_faithfulness import (
    check_faithfulness as run_faithfulness_check,
)
from app.agent.nodes.compact_memory import compact_memory
from app.agent.nodes.intent_router import intent_router, route_after_intent
from app.agent.nodes.refuse_anwser import refuse_anwser
from app.agent.state import AgentState
from app.core.config import (
    CHECK_FAITHFULNESS,
    DEFAULT_MODEL,
    MAX_SEARCHES,
    env_str,
)
from app.observability.tracing import TracingGraph, get_trace_logger
from app.retrieval.search import search_knowledge


def build_graph(
    max_searches: int = MAX_SEARCHES,
    log_dir: str | os.PathLike[str] | None = None,
    enable_faithfulness_check: bool | None = None,
):
    faithfulness_enabled = (
        CHECK_FAITHFULNESS
        if enable_faithfulness_check is None
        else enable_faithfulness_check
    )
    llm = build_main_llm()
    check_llm = build_check_llm() if faithfulness_enabled else None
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
            return "check_faithfulness" if faithfulness_enabled else "compact_memory"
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

    def faithfulness_node(state: AgentState) -> dict[str, Any]:
        if check_llm is None:
            return {}
        return run_faithfulness_check(state, check_llm)

    builder = StateGraph(AgentState)
    builder.add_node("apply_guardrail", apply_guardrail)
    builder.add_node("intent_router", intent_router)
    builder.add_node("refuse_anwser", refuse_anwser)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("force_answer", force_answer_node)
    builder.add_node("compact_memory", compact_memory)
    if faithfulness_enabled:
        builder.add_node("check_faithfulness", faithfulness_node)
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
    builder.add_edge("refuse_anwser", "compact_memory")
    agent_routes = {"tools": "tools", "force_answer": "force_answer"}
    if faithfulness_enabled:
        agent_routes["check_faithfulness"] = "check_faithfulness"
    else:
        agent_routes["compact_memory"] = "compact_memory"
    builder.add_conditional_edges("agent", route_after_agent, agent_routes)
    builder.add_edge("tools", "agent")
    builder.add_edge("force_answer", "compact_memory")
    if faithfulness_enabled:
        builder.add_edge("check_faithfulness", "compact_memory")
    builder.add_edge("compact_memory", END)
    graph = builder.compile()

    trace_dir = (
        os.fspath(log_dir)
        if log_dir is not None
        else os.getenv("AGENT_LOG_DIR", "").strip()
    )
    if trace_dir:
        metadata = {
            "model": env_str("MAIN_MODEL", DEFAULT_MODEL),
            "max_searches": max_searches,
            "check_faithfulness": faithfulness_enabled,
        }
        if faithfulness_enabled:
            metadata["check_model"] = (
                env_str("CHECK_MODEL") or env_str("MAIN_MODEL", DEFAULT_MODEL)
            )
        logger = get_trace_logger(trace_dir, metadata=metadata)
        return TracingGraph(graph, logger)
    return graph
