"""Compatibility entrypoint; prefer app.cli.ingest_title_vectors."""

from __future__ import annotations

from app.cli.ingest_title_vectors import (
    DEFAULT_COLLECTION,
    DEFAULT_QDRANT_URL,
    main,
    parse_args,
)
from app.retrieval.embedding import (
    DEFAULT_MODEL,
    TitleEmbedder,
    load_auto_model,
    resolve_device,
    resolve_pooling,
)
from app.retrieval.ingestion import (
    build_payload,
    iter_json_files,
    point_id_for,
)
from app.retrieval.qdrant import QdrantRest
from app.retrieval.text import clean_title

__all__ = [
    "DEFAULT_COLLECTION",
    "DEFAULT_MODEL",
    "DEFAULT_QDRANT_URL",
    "QdrantRest",
    "TitleEmbedder",
    "build_payload",
    "clean_title",
    "iter_json_files",
    "load_auto_model",
    "main",
    "parse_args",
    "point_id_for",
    "resolve_device",
    "resolve_pooling",
]

if __name__ == "__main__":
    raise SystemExit(main())
