"""Turn cleaned page JSON into Qdrant title-vector points."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from tqdm import tqdm

from app.retrieval.embedding import TitleEmbedder
from app.retrieval.qdrant import QdrantRest
from app.retrieval.text import clean_title


def iter_json_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.json"))


def point_id_for(page: dict[str, Any], path: Path) -> int | str:
    raw = str(page.get("id") or "").strip()
    if raw.isdigit():
        return int(raw)
    identity = raw or str(page.get("url") or "") or str(path)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))


def build_payload(
    page: dict[str, Any],
    title: str,
    title_clean: str,
    include_answer_text: bool,
) -> dict[str, Any]:
    space = page.get("space")
    space_key = space.get("key") if isinstance(space, dict) else space
    path = page.get("path")
    if not isinstance(path, list):
        path = [str(path)] if path else []
    tags = page.get("product_tags")
    if not isinstance(tags, list):
        tags = [str(tags)] if tags else []
    answer_text = page.get("answer_text") or ""
    payload: dict[str, Any] = {
        "page_id": str(page.get("id") or ""),
        "title": title,
        "title_clean": title_clean,
        "url": page.get("url") or "",
        "space": space_key or "",
        "path": [str(x) for x in path],
        "product_family": page.get("product_family") or "",
        "product_line": page.get("product_line") or "",
        "product_tags": [str(x) for x in tags],
        "has_answer_text": bool(answer_text),
        "answer_chars": len(answer_text),
    }
    if include_answer_text:
        payload["answer_text"] = answer_text
    return payload


def run_ingestion(
    *,
    data_dir: Path,
    embedder: TitleEmbedder,
    qdrant: QdrantRest | None,
    collection: str,
    batch_size: int,
    payload_answer_text: bool,
    limit: int | None,
    quiet: bool,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    files = iter_json_files(data_dir)
    if limit is not None:
        files = files[:limit]

    record_count = 0
    embedded_count = 0
    upserted_count = 0
    skipped_empty = 0
    errors: list[tuple[str, str]] = []
    seen_ids: set[int | str] = set()

    def flush(batch: list[tuple[int | str, str, dict[str, Any]]]) -> None:
        nonlocal embedded_count, upserted_count
        if not batch:
            return
        vectors = embedder.encode([item[1] for item in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"embedding count mismatch: {len(vectors)} != {len(batch)}"
            )
        embedded_count += len(vectors)
        if qdrant is not None:
            points = [
                {"id": item[0], "vector": vector, "payload": item[2]}
                for item, vector in zip(batch, vectors)
            ]
            qdrant.upsert(collection, points)
            upserted_count += len(points)

    batch: list[tuple[int | str, str, dict[str, Any]]] = []
    iterator = tqdm(files, disable=quiet, desc="titles", unit="page")
    for path in iterator:
        try:
            page = json.loads(path.read_text(encoding="utf-8"))
            title = str(page.get("title") or "")
            title_clean = clean_title(title)
            if not title_clean:
                skipped_empty += 1
                continue
            pid = point_id_for(page, path)
            if pid in seen_ids:
                errors.append((str(path), f"duplicate point id: {pid!r}"))
                continue
            seen_ids.add(pid)
            payload = build_payload(
                page,
                title,
                title_clean,
                payload_answer_text,
            )
            batch.append((pid, title_clean, payload))
            record_count += 1
        except Exception as exc:
            errors.append((str(path), repr(exc)))
            continue
        if len(batch) >= batch_size:
            flush(batch)
            batch.clear()
    flush(batch)

    stats = {
        "files": len(files),
        "records": record_count,
        "embedded": embedded_count,
        "upserted": upserted_count,
        "skipped_empty_title": skipped_empty,
    }
    return stats, errors
