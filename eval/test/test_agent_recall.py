"""Measure retrieval recall of the full LangGraph agent pipeline.

Each question is answered by agent_pipeline; every search_knowledge call made
by the agent contributes ranked page results. A reference page is a hit when it
appears within the first K results of at least one agent search call.

Examples:
    python eval/test/test_agent_recall.py --limit 10
    python eval/test/test_agent_recall.py --ids single-001,multi-001
    python eval/test/test_agent_recall.py --recall-k 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_pipeline import MAX_SEARCHES, build_graph, build_system_prompt
from tools.search_query import get_searcher

DEFAULT_DATA = PROJECT_ROOT / "eval" / "data" / "questions.jsonl"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
STATUS_ORDER = ("ok", "no_search", "tool_error", "refused", "blocked", "error")


def _load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation data not found: {path}")
    if path.suffix == ".jsonl":
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Evaluation data must be a JSON array or JSONL: {path}")
        records = payload
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each evaluation record must be a JSON object")
        if not record.get("id") or not record.get("question"):
            raise ValueError(f"Record is missing id or question: {record!r}")
        if not record.get("reference_ids") or not record.get("references"):
            raise ValueError(f"Record has no reference pages: {record.get('id')}")
    return records


def _string_keys(item: dict[str, Any]) -> list[str]:
    keys = []
    page_id = str(item.get("page_id") or "").strip()
    url = str(item.get("url") or "").strip()
    if page_id:
        keys.append(page_id)
    if url:
        keys.append(url)
    return keys


def _extract_retrieval(
    messages: list[Any],
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    args_by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            if call.get("name") == "search_knowledge":
                args_by_id[str(call.get("id") or "")] = call.get("args") or {}

    calls: list[dict[str, Any]] = []
    best_rank: dict[str, int] = {}
    errors: list[str] = []

    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if message.name and message.name != "search_knowledge":
            continue

        args = args_by_id.get(str(message.tool_call_id or ""), {})
        call_info: dict[str, Any] = {
            "call": len(calls) + 1,
            "query": args.get("query"),
            "product": args.get("product"),
            "top_k": args.get("top_k"),
            "num_results": 0,
            "page_ids": [],
        }
        calls.append(call_info)

        content = message.content
        if not isinstance(content, str):
            errors.append(
                f"call {call_info['call']}: tool content is {type(content).__name__}"
            )
            continue
        try:
            items = json.loads(content)
        except json.JSONDecodeError as exc:
            errors.append(f"call {call_info['call']}: invalid JSON ({exc})")
            continue
        if not isinstance(items, list):
            errors.append(f"call {call_info['call']}: result is not a JSON list")
            continue

        page_ids: list[str] = []
        for rank, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            page_id = str(item.get("page_id") or "").strip()
            if page_id:
                page_ids.append(page_id)
            for key in _string_keys(item):
                previous = best_rank.get(key)
                if previous is None or rank < previous:
                    best_rank[key] = rank
        call_info["num_results"] = len(items)
        call_info["page_ids"] = page_ids

    return calls, best_rank, errors


def _reference_rank(
    reference: dict[str, Any], best_rank: dict[str, int]
) -> int | None:
    page_id = str(reference.get("page_id") or "").strip()
    if page_id and page_id in best_rank:
        return best_rank[page_id]
    url = str(reference.get("url") or "").strip()
    if url and url in best_rank:
        return best_rank[url]
    return None


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _build_row(
    record: dict[str, Any],
    *,
    recall_k: int,
    elapsed_seconds: float,
    result: dict[str, Any] | None = None,
    invoke_error: str | None = None,
) -> dict[str, Any]:
    messages = list((result or {}).get("messages") or [])
    calls, best_rank, tool_errors = (
        _extract_retrieval(messages) if messages else ([], {}, [])
    )

    if invoke_error:
        status = "error"
    elif (result or {}).get("guardrail_blocked"):
        status = "blocked"
    elif not (result or {}).get("intent_related", True):
        status = "refused"
    elif not calls:
        status = "no_search"
    elif tool_errors and all(call["num_results"] == 0 for call in calls):
        status = "tool_error"
    else:
        status = "ok"

    references = record.get("references") or []
    reference_ranks: dict[str, int | None] = {}
    reciprocal_ranks: list[float] = []
    hits = 0
    for reference in references:
        page_id = str(reference.get("page_id") or reference.get("url") or "")
        rank = _reference_rank(reference, best_rank)
        reference_ranks[page_id] = rank
        if rank is not None and rank <= recall_k:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    reference_count = len(references)
    return {
        "id": record["id"],
        "group": "single" if reference_count == 1 else "multi",
        "question_type": record.get("question_type"),
        "generation_mode": record.get("generation_mode"),
        "question": record["question"],
        "product_family": record.get("product_family"),
        "product_line": record.get("product_line"),
        "has_version": bool(record.get("has_version")),
        "num_references": reference_count,
        "reference_ids": [str(value) for value in record.get("reference_ids") or []],
        "reference_titles": {
            str(reference.get("page_id") or reference.get("url") or ""): reference.get(
                "title"
            )
            for reference in references
        },
        "reference_ranks": reference_ranks,
        "hits": hits,
        "recall": _ratio(hits, reference_count),
        "full_hit": hits == reference_count,
        "mrr": _mean(reciprocal_ranks),
        "status": status,
        "guardrail_blocked": bool((result or {}).get("guardrail_blocked")),
        "intent_related": bool((result or {}).get("intent_related", True)),
        "search_calls": len(calls),
        "queries": calls,
        "tool_errors": tool_errors,
        "invoke_error": invoke_error,
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def _run_question(
    graph: Any,
    record: dict[str, Any],
    *,
    recall_k: int,
    max_searches: int,
) -> dict[str, Any]:
    initial_state = {
        "messages": [
            SystemMessage(content=build_system_prompt(max_searches)),
            HumanMessage(content=record["question"]),
        ],
        "search_count": 0,
        "guardrail_blocked": False,
        "intent_related": True,
    }
    started = time.monotonic()
    try:
        result = graph.invoke(
            initial_state,
            config={"recursion_limit": max(20, max_searches * 3 + 10)},
        )
    except Exception as exc:
        return _build_row(
            record,
            recall_k=recall_k,
            elapsed_seconds=time.monotonic() - started,
            invoke_error=f"{type(exc).__name__}: {exc}",
        )
    return _build_row(
        record,
        recall_k=recall_k,
        elapsed_seconds=time.monotonic() - started,
        result=result,
    )


def _summarize(rows: list[dict[str, Any]], recall_k: int) -> dict[str, Any]:
    question_count = len(rows)
    reference_count = sum(row["num_references"] for row in rows)
    hits = sum(row["hits"] for row in rows)
    full_hits = sum(1 for row in rows if row["full_hit"])
    status_counts = Counter(row["status"] for row in rows)
    round_histogram = Counter(row["search_calls"] for row in rows)

    return {
        "n_questions": question_count,
        "n_references": reference_count,
        f"recall@{recall_k}": _ratio(hits, reference_count),
        f"full_hit@{recall_k}": _ratio(full_hits, question_count),
        f"mrr@{recall_k}": _mean([row["mrr"] for row in rows]),
        "avg_search_calls": _mean(
            [float(row["search_calls"]) for row in rows]
        ),
        "multi_round_questions": sum(
            1 for row in rows if row["search_calls"] > 1
        ),
        "multi_round_rate": _ratio(
            sum(1 for row in rows if row["search_calls"] > 1), question_count
        ),
        "status_counts": {
            status: status_counts.get(status, 0) for status in STATUS_ORDER
        },
        "search_round_histogram": {
            str(rounds): count for rounds, count in sorted(round_histogram.items())
        },
    }


def _print_report(
    report: dict[str, Any],
    *,
    recall_k: int,
    quiet: bool,
) -> None:
    summary = report["summary"]
    labels = {
        "single": "single (1 ref)",
        "multi": "multi (>=2 refs)",
        "all": "overall",
    }
    print()
    print(
        f"Data: {report['meta']['data']} | "
        f"questions: {report['meta']['total_questions']} | "
        f"K: {recall_k} | "
        f"max_searches: {report['meta']['max_searches']}"
    )
    header = (
        f"{'group':<18}{'n':>5}{'refs':>6}"
        f"{'Recall@' + str(recall_k):>12}"
        f"{'FullHit@' + str(recall_k):>13}"
        f"{'MRR@' + str(recall_k):>10}"
        f"{'AvgCalls':>11}{'MultiRound':>12}"
    )
    print(header)
    print("-" * len(header))
    for key in ("single", "multi", "all"):
        item = summary[key]
        print(
            f"{labels[key]:<18}"
            f"{item['n_questions']:>5}"
            f"{item['n_references']:>6}"
            f"{item[f'recall@{recall_k}']:>12.2%}"
            f"{item[f'full_hit@{recall_k}']:>13.2%}"
            f"{item[f'mrr@{recall_k}']:>10.4f}"
            f"{item['avg_search_calls']:>11.2f}"
            f"{item['multi_round_rate']:>12.2%}"
        )
    print()
    print("Status:", ", ".join(
        f"{status}={summary['all']['status_counts'][status]}"
        for status in STATUS_ORDER
    ))

    if quiet:
        return
    problems = [
        row
        for row in report["questions"]
        if row["status"] != "ok" or not row["full_hit"]
    ]
    if problems:
        print()
        print(f"Questions without a full hit ({len(problems)}):")
        for row in problems[:15]:
            ranks = ", ".join(
                f"{page_id}={'miss' if rank is None else rank}"
                for page_id, rank in row["reference_ranks"].items()
            )
            print(
                f"- {row['id']} [{row['status']}] "
                f"recall={row['recall']:.2f} calls={row['search_calls']} "
                f"ranks({ranks})"
            )
        if len(problems) > 15:
            print(f"- ... {len(problems) - 15} more")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval recall of the full agent_pipeline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Questions JSON/JSONL (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--ids",
        default="",
        help="Comma-separated question IDs to evaluate, e.g. single-001,multi-001",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate at most N selected questions (default: all)",
    )
    parser.add_argument(
        "--recall-k",
        type=int,
        default=5,
        help="Recall cutoff K (default: 5)",
    )
    parser.add_argument(
        "--max-searches",
        type=int,
        default=MAX_SEARCHES,
        help=f"Agent search-round limit (default: {MAX_SEARCHES})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Report JSON path (default: eval/test/results/agent_recall_<timestamp>.json)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print the summary table",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not os.getenv("QWEN_API_KEY", "").strip():
        print(
            "QWEN_API_KEY is empty. Configure .env before running the agent evaluation.",
            file=sys.stderr,
        )
        return 2
    if args.recall_k < 1:
        print("--recall-k must be at least 1", file=sys.stderr)
        return 2
    if args.max_searches < 1:
        print("--max-searches must be at least 1", file=sys.stderr)
        return 2

    try:
        records = _load_records(args.data)
    except Exception as exc:
        print(f"Failed to load evaluation data: {exc}", file=sys.stderr)
        return 2

    if args.ids.strip():
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        selected = [record for record in records if record["id"] in wanted]
        missing = sorted(wanted - {record["id"] for record in selected})
        if missing:
            print(f"Unknown question IDs: {', '.join(missing)}", file=sys.stderr)
            return 2
        records = selected
    if args.limit > 0:
        records = records[: args.limit]
    if not records:
        print("No questions selected.", file=sys.stderr)
        return 2

    try:
        get_searcher()
    except Exception as exc:
        print(f"Retrieval index is not ready: {exc}", file=sys.stderr)
        return 2

    graph = build_graph(max_searches=args.max_searches)
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, record in enumerate(records, start=1):
        if not args.quiet:
            print(
                f"[{index}/{len(records)}] {record['id']} ...",
                end="",
                file=sys.stderr,
                flush=True,
            )
        row = _run_question(
            graph,
            record,
            recall_k=args.recall_k,
            max_searches=args.max_searches,
        )
        rows.append(row)
        if not args.quiet:
            print(
                f" {row['status']} recall={row['recall']:.2f} "
                f"calls={row['search_calls']} "
                f"time={row['elapsed_seconds']:.1f}s",
                file=sys.stderr,
            )

    elapsed = time.monotonic() - started
    summary = {
        "single": _summarize(
            [row for row in rows if row["group"] == "single"], args.recall_k
        ),
        "multi": _summarize(
            [row for row in rows if row["group"] == "multi"], args.recall_k
        ),
        "all": _summarize(rows, args.recall_k),
    }
    output = args.output
    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = DEFAULT_RESULTS_DIR / f"agent_recall_{timestamp}.json"
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "meta": {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data": str(args.data.resolve()),
            "output": str(output),
            "model": os.getenv("QWEN_MODEL", "qwen-plus"),
            "max_searches": args.max_searches,
            "recall_k": args.recall_k,
            "total_questions": len(rows),
            "total_errors": sum(1 for row in rows if row["status"] == "error"),
            "duration_seconds": round(elapsed, 3),
            "metric_definitions": {
                f"recall@{args.recall_k}": (
                    "Reference-level share of pages found within the first K "
                    "results of at least one agent search_knowledge call."
                ),
                f"full_hit@{args.recall_k}": (
                    "Question-level share where every reference page is found "
                    "within the first K results of at least one search call."
                ),
                f"mrr@{args.recall_k}": (
                    "Mean over questions of the average reciprocal rank of the "
                    "question's reference pages; pages outside K score 0."
                ),
                "search_calls": (
                    "Number of search_knowledge calls actually made by the agent."
                ),
            },
        },
        "summary": summary,
        "questions": rows,
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _print_report(report, recall_k=args.recall_k, quiet=args.quiet)
    print(f"\nReport: {output}")
    return 1 if report["meta"]["total_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
