#!/usr/bin/env python3
"""Ingest cleaned TKB titles into Qdrant as a title-only semantic baseline.

Vector input is exactly: page["title"].replace("★", "").strip()
The original title is kept in payload.title; the vector text is payload.title_clean.

Dependencies: requests, tqdm, torch, transformers. Qdrant is accessed over REST,
so qdrant-client is not required.

Examples:
  python3 ingest_title_vectors.py --dry-run --limit 5
  python3 ingest_title_vectors.py --qdrant-url http://localhost:6333
  python3 ingest_title_vectors.py --model BAAI/bge-small-zh-v1.5 --recreate

For a query, embed the same cleaned query text with the same model, pooling and
normalization settings. For BGE retrieval models, use the model's query instruction
on the query side if you use one; this script only writes document/title vectors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
import warnings
from pathlib import Path
from typing import Any

import requests
import torch
from tqdm import tqdm

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_COLLECTION = "tkb_title_baseline"
DEFAULT_QDRANT_URL = "http://localhost:6333"


def iter_json_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.json"))


def clean_title(title: str) -> str:
    return title.replace("★", "").strip()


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


def resolve_device(value: str) -> str:
    if value != "auto":
        return value
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="CUDA initialization:")
        if torch.cuda.is_available():
            return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_pooling(value: str, model_name: str) -> str:
    if value != "auto":
        return value
    return "cls" if "bge" in model_name.lower() else "mean"


def load_auto_model(model_name: str, dtype: torch.dtype, **kwargs: Any) -> Any:
    from transformers import AutoModel

    try:
        return AutoModel.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return AutoModel.from_pretrained(model_name, torch_dtype=dtype, **kwargs)


class TitleEmbedder:
    def __init__(
        self,
        model_name: str,
        device: str,
        pooling: str,
        max_length: int,
        normalize: bool,
        local_files_only: bool,
        trust_remote_code: bool,
    ) -> None:
        self.device = resolve_device(device)
        self.pooling = resolve_pooling(pooling, model_name)
        self.max_length = max_length
        self.normalize = normalize
        from transformers import AutoTokenizer

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        kwargs = {
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = load_auto_model(model_name, dtype, **kwargs)
        self.model.to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> list[list[float]]:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        hidden = self.model(**encoded).last_hidden_state
        if self.pooling == "cls":
            vectors = hidden[:, 0]
        else:
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        if self.normalize:
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
        return vectors.float().cpu().tolist()


class QdrantRest:
    def __init__(self, url: str, api_key: str | None, timeout: float) -> None:
        self.base = url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["api-key"] = api_key

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        allow_404: bool = False,
    ) -> dict[str, Any] | None:
        response = self.session.request(
            method,
            self.base + path,
            json=payload,
            params=params,
            headers=self.headers,
            timeout=self.timeout,
        )
        if allow_404 and response.status_code == 404:
            return None
        if not response.ok:
            raise RuntimeError(
                f"Qdrant {method} {path} failed: HTTP {response.status_code}: "
                f"{response.text[:800]}"
            )
        if not response.content:
            return {}
        return response.json()

    def collection(self, name: str) -> dict[str, Any] | None:
        return self.request("GET", f"/collections/{name}", allow_404=True)

    @staticmethod
    def vector_size(info: dict[str, Any]) -> int | None:
        vectors = (
            info.get("result", {})
            .get("config", {})
            .get("params", {})
            .get("vectors")
        )
        if not isinstance(vectors, dict):
            return None
        if "size" in vectors:
            return int(vectors["size"])
        for value in vectors.values():
            if isinstance(value, dict) and "size" in value:
                return int(value["size"])
        return None

    def ensure_collection(self, name: str, size: int, recreate: bool) -> None:
        info = self.collection(name)
        if info is not None and recreate:
            self.request("DELETE", f"/collections/{name}")
            info = None
        if info is not None:
            current = self.vector_size(info)
            if current != size:
                raise RuntimeError(
                    f"Qdrant collection {name!r} has vector size {current}, "
                    f"but model produces {size}. Use --recreate or another --collection."
                )
            return
        self.request(
            "PUT",
            f"/collections/{name}",
            payload={"vectors": {"size": size, "distance": "Cosine"}},
        )

    def ensure_payload_indexes(self, name: str, fields: list[str]) -> None:
        for field in fields:
            try:
                self.request(
                    "PUT",
                    f"/collections/{name}/index",
                    params={"wait": "true"},
                    payload={"field_name": field, "field_schema": "keyword"},
                )
            except RuntimeError as exc:
                if "already exists" not in str(exc).lower():
                    print(
                        f"WARNING: could not create payload index {field!r}: {exc}",
                        file=sys.stderr,
                    )

    def upsert(self, name: str, points: list[dict[str, Any]]) -> None:
        self.request(
            "PUT",
            f"/collections/{name}/points",
            params={"wait": "true"},
            payload={"points": points},
        )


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
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Qdrant collection")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace embedding model")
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
    parser.add_argument("--max-length", type=int, default=512, help="Tokenizer max length")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding/upsert batch size")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N JSON files")
    parser.add_argument("--dry-run", action="store_true", help="Embed and report without writing")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the collection (destructive)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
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
    parser.add_argument("--timeout", type=float, default=30.0, help="Qdrant HTTP timeout")
    parser.add_argument("--quiet", action="store_true", help="Only print the final report")
    parser.set_defaults(normalize=True, payload_answer_text=True, payload_index=True)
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
    files = iter_json_files(data_dir)
    if args.limit is not None:
        files = files[: args.limit]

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
        print(f"failed to load embedding model {args.model!r}: {exc}", file=sys.stderr)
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
                    args.collection, ["product_family", "product_line", "product_tags", "space"]
                )
        except (RuntimeError, requests.RequestException) as exc:
            print(f"Qdrant setup failed: {exc}", file=sys.stderr)
            print("Hint: start Qdrant or pass --dry-run to validate embeddings only.", file=sys.stderr)
            return 2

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
            raise RuntimeError(f"embedding count mismatch: {len(vectors)} != {len(batch)}")
        embedded_count += len(vectors)
        if qdrant is not None:
            points = [
                {"id": item[0], "vector": vector, "payload": item[2]}
                for item, vector in zip(batch, vectors)
            ]
            qdrant.upsert(args.collection, points)
            upserted_count += len(points)

    batch: list[tuple[int | str, str, dict[str, Any]]] = []
    iterator = tqdm(files, disable=args.quiet, desc="titles", unit="page")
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
            payload = build_payload(page, title, title_clean, args.payload_answer_text)
            batch.append((pid, title_clean, payload))
            record_count += 1
        except Exception as exc:
            errors.append((str(path), repr(exc)))
            continue
        if len(batch) >= args.batch_size:
            try:
                flush(batch)
            except Exception as exc:
                print(f"ingestion failed while writing batch: {exc}", file=sys.stderr)
                return 1
            batch.clear()
    try:
        flush(batch)
    except Exception as exc:
        print(f"ingestion failed while writing final batch: {exc}", file=sys.stderr)
        return 1

    report = {
        "files": len(files),
        "records": record_count,
        "embedded": embedded_count,
        "upserted": upserted_count,
        "skipped_empty_title": skipped_empty,
        "errors": len(errors),
        "dry_run": args.dry_run,
        "collection": None if args.dry_run else args.collection,
        "model": args.model,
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
