"""Optional structured execution tracing for the LangGraph agent."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

TRACE_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return _json_safe(value.dict())
        except Exception:
            pass
    return str(value)


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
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


def _serialize_message(message: Any) -> dict[str, Any]:
    return {
        "type": getattr(message, "type", type(message).__name__),
        "id": getattr(message, "id", None),
        "name": getattr(message, "name", None),
        "content": _json_safe(getattr(message, "content", None)),
        "tool_calls": _json_safe(getattr(message, "tool_calls", None)),
        "invalid_tool_calls": _json_safe(
            getattr(message, "invalid_tool_calls", None)
        ),
        "tool_call_id": getattr(message, "tool_call_id", None),
        "additional_kwargs": _json_safe(
            getattr(message, "additional_kwargs", None)
        ),
        "response_metadata": _json_safe(
            getattr(message, "response_metadata", None)
        ),
        "usage_metadata": _json_safe(getattr(message, "usage_metadata", None)),
    }


def _question_text(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage) or getattr(message, "type", None) == "human":
            return _message_text(message)
    return ""


def _final_answer(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) or getattr(message, "type", None) == "ai":
            text = _message_text(message)
            if text:
                return text
    return ""


def _status(state: dict[str, Any], error: str | None) -> str:
    if error:
        return "error"
    if state.get("guardrail_blocked"):
        return "blocked"
    if not state.get("intent_related", True):
        return "refused"
    if (state.get("faithfulness") or {}).get("refused"):
        return "unfaithful"
    if not state.get("search_count", 0):
        return "no_search"
    return "ok"


class TraceLogger:
    def __init__(
        self,
        base_dir: str | os.PathLike[str],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.base_dir = Path(base_dir).expanduser().resolve()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{stamp}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        self.run_dir = self.base_dir / self.run_id
        self.turns_dir = self.run_dir / "turns"
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "run.jsonl"
        self._lock = threading.Lock()
        self._turn = 0
        self.meta_path = self.run_dir / "meta.json"
        self.meta_path.write_text(
            json.dumps(
                {
                    "trace_version": TRACE_VERSION,
                    "run_id": self.run_id,
                    "created_at": _utc_now(),
                    "pid": os.getpid(),
                    "cwd": os.getcwd(),
                    "argv": sys.argv,
                    "base_dir": str(self.base_dir),
                    "run_dir": str(self.run_dir),
                    "metadata": _json_safe(metadata or {}),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def log_turn(
        self,
        input_state: dict[str, Any],
        output_state: dict[str, Any] | None,
        duration_seconds: float,
        *,
        error: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        try:
            with self._lock:
                self._turn += 1
                turn = self._turn
                state = dict(output_state or input_state or {})
                messages = list(
                    state.get("messages")
                    or (input_state or {}).get("messages")
                    or []
                )
                state_snapshot = {
                    key: value for key, value in state.items() if key != "messages"
                }
                config_snapshot = {}
                if config:
                    if config.get("metadata"):
                        config_snapshot["metadata"] = _json_safe(
                            config.get("metadata")
                        )
                    if config.get("tags"):
                        config_snapshot["tags"] = _json_safe(config.get("tags"))
                    if config.get("recursion_limit") is not None:
                        config_snapshot["recursion_limit"] = config.get(
                            "recursion_limit"
                        )

                question = _question_text(messages)
                final_answer = _final_answer(messages)
                status = _status(state, error)
                search_tool_messages = sum(
                    1
                    for message in messages
                    if getattr(message, "type", None) == "tool"
                    and getattr(message, "name", None) == "search_knowledge"
                )
                turn_id = f"turn-{turn:04d}"
                turn_path = self.turns_dir / f"{turn_id}.json"
                payload = {
                    "trace_version": TRACE_VERSION,
                    "run_id": self.run_id,
                    "turn": turn,
                    "created_at": _utc_now(),
                    "duration_seconds": round(duration_seconds, 3),
                    "status": status,
                    "error": error,
                    "question": question,
                    "state": _json_safe(state_snapshot),
                    "config": config_snapshot,
                    "message_count": len(messages),
                    "search_tool_messages": search_tool_messages,
                    "final_answer": final_answer,
                    "messages": [
                        _serialize_message(message) for message in messages
                    ],
                }
                temp_path = turn_path.with_name(f".{turn_path.name}.tmp")
                temp_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                os.replace(temp_path, turn_path)

                summary = {
                    "run_id": self.run_id,
                    "turn": turn,
                    "created_at": payload["created_at"],
                    "status": status,
                    "search_count": state.get("search_count"),
                    "guardrail_blocked": bool(
                        state.get("guardrail_blocked")
                    ),
                    "intent_related": bool(
                        state.get("intent_related", True)
                    ),
                    "duration_seconds": payload["duration_seconds"],
                    "question": question,
                    "final_answer": final_answer,
                    "turn_file": str(turn_path.relative_to(self.run_dir)),
                    "error": error,
                }
                with self.jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(summary, ensure_ascii=False) + "\n"
                    )
        except Exception as exc:
            print(f"[warn] failed to write agent trace: {exc}", file=sys.stderr)


_LOGGERS: dict[str, TraceLogger] = {}
_LOGGERS_LOCK = threading.Lock()


def get_trace_logger(
    base_dir: str | os.PathLike[str],
    metadata: dict[str, Any] | None = None,
) -> TraceLogger:
    path = str(Path(base_dir).expanduser().resolve())
    with _LOGGERS_LOCK:
        logger = _LOGGERS.get(path)
        if logger is None:
            logger = TraceLogger(path, metadata)
            _LOGGERS[path] = logger
        return logger


class TracingGraph:
    def __init__(self, graph: Any, logger: TraceLogger) -> None:
        self._graph = graph
        self._logger = logger

    def __getattr__(self, name: str) -> Any:
        return getattr(self._graph, name)

    def invoke(
        self,
        input: Any,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        started = time.monotonic()
        last_state: dict[str, Any] | None = None
        try:
            for state in self._graph.stream(
                input,
                config=config,
                stream_mode="values",
                **kwargs,
            ):
                last_state = state
        except Exception as exc:
            self._logger.log_turn(
                input,
                last_state,
                time.monotonic() - started,
                error=f"{type(exc).__name__}: {exc}",
                config=config,
            )
            raise
        if last_state is None:
            error = "agent graph stream returned no state"
            self._logger.log_turn(
                input,
                input,
                time.monotonic() - started,
                error=error,
                config=config,
            )
            raise RuntimeError(error)
        self._logger.log_turn(
            input,
            last_state,
            time.monotonic() - started,
            config=config,
        )
        return last_state

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        return self._graph.stream(*args, **kwargs)
