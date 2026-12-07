"""Command-line interface for the TKB agent."""

from __future__ import annotations

import argparse

from app.core.config import MAX_SEARCHES
from app.services.chat_service import answer_question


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
    parser.add_argument(
        "--log-dir",
        default=None,
        help=(
            "Save full structured agent traces under this directory. "
            "Defaults to the AGENT_LOG_DIR environment variable."
        ),
    )
    faithfulness_group = parser.add_mutually_exclusive_group()
    faithfulness_group.add_argument(
        "--check-faithfulness",
        dest="check_faithfulness",
        action="store_true",
        default=None,
        help="Enable the final faithfulness check (default: enabled).",
    )
    faithfulness_group.add_argument(
        "--no-check-faithfulness",
        dest="check_faithfulness",
        action="store_false",
        help="Disable the final faithfulness check.",
    )
    args = parser.parse_args()

    question = (args.question or input("问题：")).strip()
    if not question:
        parser.error("question is empty")

    print(
        answer_question(
            question,
            max_searches=max(1, args.max_searches),
            log_dir=args.log_dir,
            enable_faithfulness_check=args.check_faithfulness,
        )
    )


if __name__ == "__main__":
    main()
