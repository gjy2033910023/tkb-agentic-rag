#!/usr/bin/env python3
"""Ingest cleaned TKB titles into Qdrant as a title-only semantic baseline.

Vector input is exactly: page["title"].replace("★", "").strip()
The original title is kept in payload.title; the vector text is payload.title_clean.

Dependencies: requests, tqdm, torch, transformers. Qdrant is accessed over REST,
so qdrant-client is not required.

Examples:
  python3 -m app.cli.ingest_title_vectors --dry-run --limit 5
  python3 -m app.cli.ingest_title_vectors --qdrant-url http://localhost:6333
  python3 -m app.cli.ingest_title_vectors --model BAAI/bge-small-zh-v1.5 --recreate

For a query, embed the same cleaned query text with the same model, pooling and
normalization settings. For BGE retrieval models, use the model's query instruction
on the query side if you use one; this script only writes document/title vectors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

from app.core.config import ROOT
from app.retrieval.embedding import DEFAULT_MODEL, TitleEmbedder
from app.retrieval.ingestion import run_ingestion
from app.retrieval.qdrant import QdrantRest

load_dotenv(ROOT / ".env")

DEFAULT_COLLECTION = "tkb_title_baseline"
DEFAULT_QDRANT_URL = "http://localhost:6333"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest cleaned page titles into Qdrant as a title-only vector baseline."
    )
    parser.add_argument("--data-dir", default="source-data", help="JSON tree root")
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL),
        help="Qdrant base URL",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("QDRANT_API_KEY"),
        help="Qdrant API key (or QDRANT_API_KEY)",
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("QDRANT_COLLECTION", DEFAULT_COLLECTION),
        help="Qdrant collection",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL),
        help="HuggingFace embedding model",
    )
    parser.add_argument(
        "--hf-endpoint",
        default=os.environ.get("HF_ENDPOINT"),
        help="HuggingFace endpoint, e.g. https://hf-mirror.com",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Torch device",
    )
    parser.add_argument(
        "--pooling",
        default="auto",
        choices=["auto", "cls", "mean"],
        help="auto uses CLS for BGE models and mean pooling otherwise",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=int(os.environ.get("EMBEDDING_MAX_LENGTH", "512")),
        help="Tokenizer max length",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding/upsert batch size",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N JSON files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Embed and report without writing",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the collection (destructive)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        default=os.environ.get("EMBEDDING_LOCAL_FILES_ONLY", "").lower()
        in {"1", "true", "yes"},
        help="Do not download model files",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to transformers",
    )
    parser.add_argument(
        "--no-normalize",
        dest="normalize",
        action="store_false",
        help="Do not L2-normalize vectors",
    )
    parser.add_argument(
        "--no-payload-answer-text",
        dest="payload_answer_text",
        action="store_false",
        help="Do not store answer_text in Qdrant payload",
    )
    parser.add_argument(
        "--no-payload-index",
        dest="payload_index",
        action="store_false",
        help="Do not create keyword payload indexes",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Qdrant HTTP timeout",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print the final report",
    )
    parser.set_defaults(
        normalize=True,
        payload_answer_text=True,
        payload_index=True,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        print("--batch-size must be positive", file=sys.stderr)
        return 2
    if args.max_length <= 0:
        print("--max-length must be positive", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("--timeout must be positive", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 0:
        print("--limit must be non-negative", file=sys.stderr)
        return 2
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"data dir not found: {data_dir}", file=sys.stderr)
        return 2

    try:
        embedder = TitleEmbedder(
            model_name=args.model,
            device=args.device,
            pooling=args.pooling,
            max_length=args.max_length,
            normalize=args.normalize,
            local_files_only=args.local_files_only,
            trust_remote_code=args.trust_remote_code,
        )
    except Exception as exc:
        print(
            f"failed to load embedding model {args.model!r}: {exc}",
            file=sys.stderr,
        )
        print(
            "Hint: set --hf-endpoint https://hf-mirror.com, use --local-files-only "
            "with a cached model, or pass --model.",
            file=sys.stderr,
        )
        return 2

    qdrant: QdrantRest | None = None
    if not args.dry_run:
        qdrant = QdrantRest(args.qdrant_url, args.api_key, args.timeout)
        try:
            qdrant.ensure_collection(args.collection, embedder.dim, args.recreate)
            if args.payload_index:
                qdrant.ensure_payload_indexes(
                    args.collection,
                    ["product_family", "product_line", "product_tags", "space"],
                )
        except (RuntimeError, requests.RequestException) as exc:
            print(f"Qdrant setup failed: {exc}", file=sys.stderr)
            print(
                "Hint: start Qdrant or pass --dry-run to validate embeddings only.",
                file=sys.stderr,
            )
            return 2

    try:
        stats, errors = run_ingestion(
            data_dir=data_dir,
            embedder=embedder,
            qdrant=qdrant,
            collection=args.collection,
            batch_size=args.batch_size,
            payload_answer_text=args.payload_answer_text,
            limit=args.limit,
            quiet=args.quiet,
        )
    except Exception as exc:
        print(f"ingestion failed while writing: {exc}", file=sys.stderr)
        return 1

    report = {
        **stats,
        "errors": len(errors),
        "dry_run": args.dry_run,
        "collection": None if args.dry_run else args.collection,
        "model": embedder.model_name,
        "vector_size": embedder.dim,
        "pooling": embedder.pooling,
        "normalize": embedder.normalize,
        "device": embedder.device,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        for path, err in errors[:20]:
            print(f"ERROR {path}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
