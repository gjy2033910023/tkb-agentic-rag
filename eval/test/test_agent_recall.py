"""Measure retrieval recall of the full LangGraph agent pipeline.

Each question is answered by agent_pipeline; every search_knowledge call made
by the agent contributes ranked page results. A reference page is a hit when it
appears within the first K results of at least one agent search call.

Examples:
    python eval/test/test_agent_recall.py --limit 10
    python eval/test/test_agent_recall.py --ids single-001,multi-001
    python eval/test/test_agent_recall.py --recall-k 5
    CHECK_FAITHFULNESS=false python eval/test/test_agent_recall.py --limit 10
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

from app.agent.graph import build_graph
from app.agent.prompts import build_system_prompt
from app.core.config import MAX_SEARCHES
from app.retrieval.search import get_searcher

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
) -> tuple[list[dict[str, Any]], list[str]]:
    args_by_id: dict[str, dict[str, Any]] = {}
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            if call.get("name") == "search_knowledge":
                args_by_id[str(call.get("id") or "")] = call.get("args") or {}

    calls: list[dict[str, Any]] = []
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
            "page_ranks": {},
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
        page_ranks: dict[str, int] = {}
        for rank, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            page_id = str(item.get("page_id") or "").strip()
            if page_id:
                page_ids.append(page_id)
            for key in _string_keys(item):
                previous = page_ranks.get(key)
                if previous is None or rank < previous:
                    page_ranks[key] = rank
        call_info["num_results"] = len(items)
        call_info["page_ids"] = page_ids
        call_info["page_ranks"] = page_ranks

    return calls, errors


def _reference_rank(
    reference: dict[str, Any], page_ranks: dict[str, int]
) -> int | None:
    page_id = str(reference.get("page_id") or "").strip()
    if page_id and page_id in page_ranks:
        return page_ranks[page_id]
    url = str(reference.get("url") or "").strip()
    if url and url in page_ranks:
        return page_ranks[url]
    return None


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _round_metrics(
    call: dict[str, Any],
    references: list[dict[str, Any]],
    recall_k: int,
) -> dict[str, Any]:
    reference_ranks: dict[str, int | None] = {}
    reciprocal_ranks: list[float] = []
    hits = 0
    for reference in references:
        page_id = str(reference.get("page_id") or reference.get("url") or "")
        rank = _reference_rank(reference, call["page_ranks"])
        reference_ranks[page_id] = rank
        if rank is not None and rank <= recall_k:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    reference_count = len(references)
    return {
        "call": call["call"],
        "query": call.get("query"),
        "product": call.get("product"),
        "top_k": call.get("top_k"),
        "num_results": call.get("num_results", 0),
        "reference_ranks": reference_ranks,
        "hits": hits,
        "recall": _ratio(hits, reference_count),
        "full_hit": hits == reference_count,
        "mrr": _mean(reciprocal_ranks),
    }


def _build_row(
    record: dict[str, Any],
    *,
    recall_k: int,
    elapsed_seconds: float,
    result: dict[str, Any] | None = None,
    invoke_error: str | None = None,
) -> dict[str, Any]:
    messages = list((result or {}).get("messages") or [])
    calls, tool_errors = _extract_retrieval(messages) if messages else ([], [])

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
    first_round = (
        _round_metrics(calls[0], references, recall_k)
        if len(calls) >= 2
        else None
    )
    last_round = (
        _round_metrics(calls[-1], references, recall_k)
        if calls
        else None
    )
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
        "first_round": first_round,
        "last_round": last_round,
        "first_round_used": first_round is not None,
        "last_round_used": last_round is not None,
        "status": status,
        "guardrail_blocked": bool((result or {}).get("guardrail_blocked")),
        "intent_related": bool((result or {}).get("intent_related", True)),
        "search_calls": len(calls),
        "search_rounds": calls,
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


def _summarize_round(
    rows: list[dict[str, Any]],
    recall_k: int,
    round_key: str,
) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    excluded_no_search = 0
    excluded_single_round = 0
    for row in rows:
        if row["search_calls"] == 0:
            excluded_no_search += 1
            continue
        if round_key == "first_round" and row["search_calls"] == 1:
            excluded_single_round += 1
            continue
        selected.append(row)

    round_values = [row[round_key] for row in selected]
    reference_count = sum(row["num_references"] for row in selected)
    hits = sum(value["hits"] for value in round_values)
    full_hits = sum(1 for value in round_values if value["full_hit"])

    return {
        "n_group_questions": len(rows),
        "n_questions": len(selected),
        "applicable": bool(selected),
        "n_references": reference_count,
        "excluded_no_search": excluded_no_search,
        "excluded_single_round": excluded_single_round,
        f"recall@{recall_k}": _ratio(hits, reference_count),
        f"full_hit@{recall_k}": _ratio(full_hits, len(selected)),
        f"mrr@{recall_k}": _mean([value["mrr"] for value in round_values]),
    }


def _summarize_search_rounds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    question_count = len(rows)
    searched = [row for row in rows if row["search_calls"] > 0]
    status_counts = Counter(row["status"] for row in rows)
    round_histogram = Counter(row["search_calls"] for row in rows)
    multi_round_questions = sum(
        1 for row in rows if row["search_calls"] > 1
    )

    return {
        "n_questions": question_count,
        "questions_with_search": len(searched),
        "searched_rate": _ratio(len(searched), question_count),
        "total_search_rounds": sum(row["search_calls"] for row in rows),
        "avg_search_calls": _mean(
            [float(row["search_calls"]) for row in rows]
        ),
        "avg_search_calls_when_searched": _mean(
            [float(row["search_calls"]) for row in searched]
        ),
        "multi_round_questions": multi_round_questions,
        "multi_round_rate": _ratio(multi_round_questions, question_count),
        "status_counts": {
            status: status_counts.get(status, 0) for status in STATUS_ORDER
        },
        "search_round_histogram": {
            str(rounds): count for rounds, count in sorted(round_histogram.items())
        },
    }


def _format_round(round_data: dict[str, Any] | None) -> str:
    if round_data is None:
        return "not included"
    ranks = ", ".join(
        f"{page_id}={'miss' if rank is None else rank}"
        for page_id, rank in round_data["reference_ranks"].items()
    )
    return (
        f"recall={round_data['recall']:.2f} "
        f"full_hit={round_data['full_hit']} ranks({ranks})"
    )


def _print_round_table(
    title: str,
    note: str,
    section: dict[str, dict[str, Any]],
    recall_k: int,
) -> None:
    labels = {
        "single": "single (1 ref)",
        "multi": "multi (>=2 refs)",
        "all": "overall",
    }
    print()
    print(title)
    print(note)
    header = (
        f"{'group':<18}{'n':>5}{'refs':>6}"
        f"{'Recall@' + str(recall_k):>12}"
        f"{'FullHit@' + str(recall_k):>13}"
        f"{'MRR@' + str(recall_k):>10}"
    )
    print(header)
    print("-" * len(header))
    for key in ("single", "multi", "all"):
        item = section[key]
        if item["applicable"]:
            recall = f"{item[f'recall@{recall_k}']:>12.2%}"
            full_hit = f"{item[f'full_hit@{recall_k}']:>13.2%}"
            mrr = f"{item[f'mrr@{recall_k}']:>10.4f}"
        else:
            recall = f"{'n/a':>12}"
            full_hit = f"{'n/a':>13}"
            mrr = f"{'n/a':>10}"
        print(
            f"{labels[key]:<18}"
            f"{item['n_questions']:>5}"
            f"{item['n_references']:>6}"
            f"{recall}{full_hit}{mrr}"
        )
    overall = section["all"]
    exclusions = [f"no_search={overall['excluded_no_search']}"]
    if overall["excluded_single_round"]:
        exclusions.append(
            f"single_round={overall['excluded_single_round']}"
        )
    print("Excluded: " + ", ".join(exclusions))


def _print_rounds_table(section: dict[str, dict[str, Any]]) -> None:
    labels = {
        "single": "single (1 ref)",
        "multi": "multi (>=2 refs)",
        "all": "overall",
    }
    print()
    print("Search rounds")
    header = (
        f"{'group':<18}{'questions':>10}{'searched':>9}"
        f"{'TotalRounds':>13}{'AvgCalls':>10}"
        f"{'AvgSearched':>12}{'MultiRound':>12}"
    )
    print(header)
    print("-" * len(header))
    for key in ("single", "multi", "all"):
        item = section[key]
        print(
            f"{labels[key]:<18}"
            f"{item['n_questions']:>10}"
            f"{item['questions_with_search']:>9}"
            f"{item['total_search_rounds']:>13}"
            f"{item['avg_search_calls']:>10.2f}"
            f"{item['avg_search_calls_when_searched']:>12.2f}"
            f"{item['multi_round_rate']:>12.2%}"
        )


def _print_report(
    report: dict[str, Any],
    *,
    recall_k: int,
    quiet: bool,
) -> None:
    summary = report["summary"]
    print()
    print(
        f"Data: {report['meta']['data']} | "
        f"questions: {report['meta']['total_questions']} | "
        f"K: {recall_k} | "
        f"max_searches: {report['meta']['max_searches']}"
    )

    _print_round_table(
        "First search_knowledge round",
        (
            "Questions with >=2 search calls. Single-round questions are "
            "counted only in the last round; no-search questions are excluded."
        ),
        summary["first_round"],
        recall_k,
    )
    _print_round_table(
        "Last search_knowledge round",
        (
            "Questions with >=1 search call. Single-round questions are "
            "included here; no-search questions are excluded."
        ),
        summary["last_round"],
        recall_k,
    )
    _print_rounds_table(summary["search_rounds"])
    print()
    print("Status:", ", ".join(
        f"{status}={summary['search_rounds']['all']['status_counts'][status]}"
        for status in STATUS_ORDER
    ))

    if quiet:
        return
    problems = [
        row
        for row in report["questions"]
        if row["status"] != "ok"
        or (
            row["first_round"] is not None
            and not row["first_round"]["full_hit"]
        )
        or (
            row["last_round"] is not None
            and not row["last_round"]["full_hit"]
        )
    ]
    if problems:
        print()
        print(f"Questions with a first/last round miss ({len(problems)}):")
        for row in problems[:15]:
            print(
                f"- {row['id']} [{row['status']}] "
                f"calls={row['search_calls']}"
            )
            print(f"  first: {_format_round(row['first_round'])}")
            print(f"  last:  {_format_round(row['last_round'])}")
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
        help="Only print the summary tables",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not os.getenv("MAIN_API_KEY", "").strip():
        print(
            "MAIN_API_KEY is empty. Configure .env before running the agent evaluation.",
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
            first_recall = (
                "-"
                if row["first_round"] is None
                else f"{row['first_round']['recall']:.2f}"
            )
            last_recall = (
                "-"
                if row["last_round"] is None
                else f"{row['last_round']['recall']:.2f}"
            )
            print(
                f" {row['status']} first={first_recall} last={last_recall} "
                f"calls={row['search_calls']} "
                f"time={row['elapsed_seconds']:.1f}s",
                file=sys.stderr,
            )

    elapsed = time.monotonic() - started
    single_rows = [row for row in rows if row["group"] == "single"]
    multi_rows = [row for row in rows if row["group"] == "multi"]
    summary = {
        "first_round": {
            "single": _summarize_round(
                single_rows, args.recall_k, "first_round"
            ),
            "multi": _summarize_round(
                multi_rows, args.recall_k, "first_round"
            ),
            "all": _summarize_round(rows, args.recall_k, "first_round"),
        },
        "last_round": {
            "single": _summarize_round(
                single_rows, args.recall_k, "last_round"
            ),
            "multi": _summarize_round(
                multi_rows, args.recall_k, "last_round"
            ),
            "all": _summarize_round(rows, args.recall_k, "last_round"),
        },
        "search_rounds": {
            "single": _summarize_search_rounds(single_rows),
            "multi": _summarize_search_rounds(multi_rows),
            "all": _summarize_search_rounds(rows),
        },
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
            "model": os.getenv("MAIN_MODEL", "qwen-plus"),
            "max_searches": args.max_searches,
            "recall_k": args.recall_k,
            "total_questions": len(rows),
            "total_errors": sum(1 for row in rows if row["status"] == "error"),
            "total_search_rounds": summary["search_rounds"]["all"][
                "total_search_rounds"
            ],
            "duration_seconds": round(elapsed, 3),
            "metric_definitions": {
                f"first_recall@{args.recall_k}": (
                    "Reference-level recall of the first search_knowledge call. "
                    "Only questions with at least 2 search calls are included; "
                    "single-round questions are counted only in the last round."
                ),
                f"last_recall@{args.recall_k}": (
                    "Reference-level recall of the last search_knowledge call. "
                    "Questions with at least 1 search call are included; "
                    "no-search questions are excluded."
                ),
                f"full_hit@{args.recall_k}": (
                    "Question-level share where every reference page is found "
                    "within the first K results of the evaluated round."
                ),
                f"mrr@{args.recall_k}": (
                    "Mean over questions of the average reciprocal rank of the "
                    "question's reference pages in the evaluated round; pages "
                    "outside K score 0."
                ),
                "avg_search_calls": (
                    "Mean number of search_knowledge calls per question, "
                    "including questions with 0 calls."
                ),
                "total_search_rounds": (
                    "Total number of search_knowledge calls made by the agent."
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
