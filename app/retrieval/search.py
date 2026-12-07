from __future__ import annotations

import gzip
import json
import os
import re
import sys
import threading
from collections import defaultdict
from typing import Any

import jieba
import requests
import torch
from dotenv import load_dotenv
from langchain_core.tools import tool
from rank_bm25 import BM25Okapi

from app.retrieval.embedding import (
    DEFAULT_MODEL as DEFAULT_EMBEDDING_MODEL,
    TitleEmbedder,
    resolve_device,
)
from app.retrieval.text import clean_title

load_dotenv()

__all__ = ["search_knowledge", "get_searcher"]

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "tkb_title_baseline")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
EMBEDDING_MAX_LENGTH = int(os.getenv("EMBEDDING_MAX_LENGTH", "512"))
EMBEDDING_LOCAL_ONLY = os.getenv("EMBEDDING_LOCAL_FILES_ONLY", "true").lower() in {
    "1",
    "true",
    "yes",
}
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))

VECTOR_CANDIDATES = int(os.getenv("VECTOR_CANDIDATES", "30"))
BM25_CANDIDATES = int(os.getenv("BM25_CANDIDATES", "30"))
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "10"))
RRF_K = int(os.getenv("RRF_K", "60"))
BM25_MAX_ANSWER_CHARS = int(os.getenv("BM25_MAX_ANSWER_CHARS", "1200"))
BM25_CACHE_PATH = os.getenv(
    "BM25_CACHE_PATH",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".cache",
        "tkb_bm25_corpus.json.gz",
    ),
)
BM25_CACHE_VERSION = 2
RERANK_MODEL = os.getenv("RERANK_MODEL", "mixedbread-ai/mxbai-rerank-xsmall-v1")
RERANK_DEVICE = os.getenv("RERANK_DEVICE", EMBEDDING_DEVICE)
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "320"))
RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "10"))
RERANK_LOCAL_ONLY = os.getenv("RERANK_LOCAL_FILES_ONLY", "true").lower() in {
    "1",
    "true",
    "yes",
}
TORCH_NUM_THREADS = int(os.getenv("TORCH_NUM_THREADS", "4"))
if TORCH_NUM_THREADS > 0:
    torch.set_num_threads(TORCH_NUM_THREADS)

PRODUCT_FIELDS = ("product_family", "product_line", "product_tags")
PRODUCT_ALIASES = (
    ("中望cad", "ZWCAD"),
    ("zwcad", "ZWCAD"),
    ("中望2d", "ZWCAD"),
    ("中望3d", "ZW3D"),
    ("zw3d", "ZW3D"),
    ("中望cam", "CAM加工"),
    ("中望电磁", "ZWSIM"),
    ("zwsim", "ZWSIM"),
    ("中望plm", "PLM"),
    ("中望云", "Cloud2D"),
    ("cloud2d", "Cloud2D"),
)

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fff]+$")
_TOKEN_STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "及",
    "或",
    "是",
    "在",
    "有",
    "无",
    "如何",
    "怎么",
    "怎样",
    "什么",
    "为什么",
    "请问",
    "一个",
    "这个",
    "那个",
    "可以",
    "需要",
    "进行",
    "使用",
    "方法",
}


def _norm_product(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(value)).casefold()


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in jieba.lcut_for_search(str(text).lower()):
        token = token.strip()
        if not token or token in _TOKEN_STOPWORDS or not _TOKEN_RE.match(token):
            continue
        tokens.append(token)
    return tokens


jieba.setLogLevel(60)


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        device: str,
        max_length: int,
        batch_size: int,
        local_files_only: bool,
    ) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = resolve_device(device)
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        kwargs = {
            "local_files_only": local_files_only,
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, dtype=dtype, **kwargs
            )
        except TypeError as exc:
            if "dtype" not in str(exc):
                raise
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, torch_dtype=dtype, **kwargs
            )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def score(self, query: str, documents: list[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start : start + self.batch_size]
            encoded = self.tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**encoded).logits.view(-1)
            scores.extend(torch.sigmoid(logits).float().cpu().tolist())
        return scores



class KnowledgeSearcher:
    def __init__(self) -> None:
        self.qdrant_url = QDRANT_URL
        self.collection = QDRANT_COLLECTION
        self.session = requests.Session()
        self._bm25_docs: list[dict[str, Any]] = []
        self._bm25_all: BM25Okapi | None = None
        self._bm25_cache: dict[tuple[str, ...], tuple[BM25Okapi | None, list[dict[str, Any]]]] = {}
        self._load_corpus()
        self.embedder = TitleEmbedder(
            model_name=EMBEDDING_MODEL,
            device=EMBEDDING_DEVICE,
            pooling="auto",
            max_length=EMBEDDING_MAX_LENGTH,
            normalize=True,
            local_files_only=EMBEDDING_LOCAL_ONLY,
            trust_remote_code=False,
        )
        self.reranker = CrossEncoderReranker(
            model_name=RERANK_MODEL,
            device=RERANK_DEVICE,
            max_length=RERANK_MAX_LENGTH,
            batch_size=RERANK_BATCH_SIZE,
            local_files_only=RERANK_LOCAL_ONLY,
        )

    def _collection_points_count(self) -> int:
        try:
            response = self.session.get(
                f"{self.qdrant_url}/collections/{self.collection}",
                timeout=30,
            )
            response.raise_for_status()
            return int(response.json().get("result", {}).get("points_count", 0) or 0)
        except Exception as exc:
            raise RuntimeError(
                f"Could not reach Qdrant at {self.qdrant_url}. "
                "Make sure Qdrant is running."
            ) from exc

    def _cache_path(self) -> str:
        return os.path.abspath(BM25_CACHE_PATH) if BM25_CACHE_PATH else ""

    def _load_corpus(self) -> None:
        points_count = self._collection_points_count()
        cached = self._load_cached_corpus(points_count)
        if cached is not None:
            docs, product_values = cached
            self._set_corpus(docs, product_values)
            return
        docs, product_values = self._build_corpus_from_qdrant()
        self._set_corpus(docs, product_values)
        self._save_cached_corpus(points_count, docs, product_values)

    def _load_cached_corpus(
        self, points_count: int
    ) -> tuple[list[dict[str, Any]], list[str]] | None:
        path = self._cache_path()
        if not path or not os.path.exists(path):
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload.get("version") != BM25_CACHE_VERSION:
                return None
            if payload.get("collection") != self.collection:
                return None
            if int(payload.get("points_count") or -1) != points_count:
                return None
            if int(payload.get("max_answer_chars") or -1) != BM25_MAX_ANSWER_CHARS:
                return None
            docs = payload.get("docs")
            product_values = payload.get("product_values")
            if not isinstance(docs, list) or not isinstance(product_values, list):
                return None
            for doc in docs:
                if not isinstance(doc, dict):
                    return None
                if not isinstance(doc.get("record"), dict):
                    return None
                if not isinstance(doc.get("tokens"), list):
                    return None
                norms = doc.get("product_norms")
                if not isinstance(norms, list):
                    return None
                doc["product_norms"] = {str(value) for value in norms}
            return docs, [str(value) for value in product_values]
        except Exception as exc:
            print(f"[warn] failed to load BM25 cache: {exc}", file=sys.stderr)
            return None

    def _build_corpus_from_qdrant(
        self,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        docs: list[dict[str, Any]] = []
        product_values: set[str] = set()
        offset: Any = None
        try:
            while True:
                body: dict[str, Any] = {
                    "limit": 1000,
                    "with_payload": True,
                    "with_vector": False,
                }
                if offset is not None:
                    body["offset"] = offset
                response = self.session.post(
                    f"{self.qdrant_url}/collections/{self.collection}/points/scroll",
                    json=body,
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()["result"]
                for point in result.get("points", []):
                    payload = point.get("payload") or {}
                    record = self._payload_to_record(payload, point.get("id"))
                    title = record["title_clean"] or clean_title(record["title"])
                    answer_text = record["answer_text"]
                    if BM25_MAX_ANSWER_CHARS > 0:
                        answer_text = answer_text[:BM25_MAX_ANSWER_CHARS]
                    tokens = _tokenize(title) * 3 + _tokenize(answer_text)
                    product_norms = {
                        _norm_product(value)
                        for value in [
                            record["product_family"],
                            record["product_line"],
                            *record["product_tags"],
                        ]
                        if value
                    }
                    docs.append(
                        {
                            "record": record,
                            "tokens": tokens,
                            "product_norms": product_norms,
                        }
                    )
                    for field in PRODUCT_FIELDS:
                        value = record[field]
                        if isinstance(value, list):
                            product_values.update(str(item) for item in value if item)
                        elif value:
                            product_values.add(str(value))
                offset = result.get("next_page_offset")
                if offset is None:
                    break
        except Exception as exc:
            raise RuntimeError(
                f"Could not load TKB corpus from Qdrant at {self.qdrant_url}. "
                "Make sure Qdrant is running."
            ) from exc

        return docs, sorted(
            value for value in product_values if value and value != "None"
        )

    def _set_corpus(
        self,
        docs: list[dict[str, Any]],
        product_values: list[str],
    ) -> None:
        self._bm25_docs = docs
        self.product_values = product_values
        tokenized = [doc["tokens"] for doc in docs]
        self._bm25_all = BM25Okapi(tokenized) if docs and any(tokenized) else None
        self._bm25_cache = {}

    def _save_cached_corpus(
        self,
        points_count: int,
        docs: list[dict[str, Any]],
        product_values: list[str],
    ) -> None:
        path = self._cache_path()
        if not path:
            return
        try:
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            temp_path = f"{path}.tmp"
            serializable_docs = []
            for doc in docs:
                item = dict(doc)
                item["product_norms"] = sorted(item.get("product_norms") or [])
                serializable_docs.append(item)
            with gzip.open(temp_path, "wt", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": BM25_CACHE_VERSION,
                        "collection": self.collection,
                        "points_count": points_count,
                        "max_answer_chars": BM25_MAX_ANSWER_CHARS,
                        "docs": serializable_docs,
                        "product_values": product_values,
                    },
                    handle,
                    ensure_ascii=False,
                )
            os.replace(temp_path, path)
        except Exception as exc:
            print(f"[warn] failed to save BM25 cache: {exc}", file=sys.stderr)

    def _product_candidates(self, product: str) -> list[str]:
        raw = product.strip()
        if not raw:
            return []
        norm = _norm_product(raw)
        variants: set[str] = {raw, norm}

        for alias, canonical in PRODUCT_ALIASES:
            alias_norm = _norm_product(alias)
            if norm == alias_norm:
                variants.add(canonical)
            elif alias_norm in norm:
                suffix = norm.replace(alias_norm, "", 1)
                variants.add(canonical + suffix)

        if norm.startswith("中望"):
            variants.add(norm[2:])

        for value in self.product_values:
            value_norm = _norm_product(value)
            if not value_norm:
                continue
            if norm == value_norm or (len(norm) >= 2 and norm in value_norm):
                variants.add(value)
            if any(_norm_product(candidate) == value_norm for candidate in variants):
                variants.add(value)

        return sorted(variants)

    def _build_filter(self, product: str | None) -> dict[str, Any] | None:
        if not product or not product.strip():
            return None
        candidates = self._product_candidates(product)
        if not candidates:
            return None
        return {
            "should": [
                {"key": field, "match": {"any": candidates}}
                for field in PRODUCT_FIELDS
            ]
        }

    def _vector_search(
        self,
        query: str,
        top_k: int,
        product: str | None,
    ) -> list[dict[str, Any]]:
        vector = self.embedder.encode([query])[0]
        body: dict[str, Any] = {
            "vector": vector,
            "limit": top_k,
            "with_payload": True,
        }
        qdrant_filter = self._build_filter(product)
        if qdrant_filter is not None:
            body["filter"] = qdrant_filter
        response = self.session.post(
            f"{self.qdrant_url}/collections/{self.collection}/points/search",
            json=body,
            timeout=60,
        )
        response.raise_for_status()
        hits = response.json().get("result", [])
        records: list[dict[str, Any]] = []
        for rank, hit in enumerate(hits, start=1):
            record = self._hit_to_record(hit)
            record["vector_rank"] = rank
            record["vector_score"] = record.get("score")
            records.append(record)
        return records

    def _bm25_index_for(
        self, product: str | None
    ) -> tuple[BM25Okapi | None, list[dict[str, Any]]]:
        if not product or not product.strip():
            return self._bm25_all, self._bm25_docs

        candidates = self._product_candidates(product)
        candidate_norms = {_norm_product(value) for value in candidates if value}
        if not candidate_norms:
            return None, []

        cache_key = tuple(sorted(candidate_norms))
        cached = self._bm25_cache.get(cache_key)
        if cached is None:
            docs = [
                doc
                for doc in self._bm25_docs
                if doc["product_norms"] & candidate_norms
            ]
            tokenized = [doc["tokens"] for doc in docs]
            index = BM25Okapi(tokenized) if docs and any(tokenized) else None
            cached = (index, docs)
            self._bm25_cache[cache_key] = cached
        return cached

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        product: str | None,
    ) -> list[dict[str, Any]]:
        index, docs = self._bm25_index_for(product)
        query_tokens = _tokenize(query)
        if index is None or not query_tokens:
            return []
        scores = index.get_scores(query_tokens)
        ranked = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )
        records: list[dict[str, Any]] = []
        for doc_index in ranked:
            score = float(scores[doc_index])
            if score <= 0:
                break
            record = dict(docs[doc_index]["record"])
            record["bm25_rank"] = len(records) + 1
            record["bm25_score"] = round(score, 6)
            records.append(record)
            if len(records) >= top_k:
                break
        return records

    @staticmethod
    def _rrf_fuse(
        vector_records: list[dict[str, Any]],
        bm25_records: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        scores: dict[str, float] = defaultdict(float)
        merged: dict[str, dict[str, Any]] = {}

        for source, records in (
            ("vector", vector_records),
            ("bm25", bm25_records),
        ):
            for rank, record in enumerate(records, start=1):
                key = str(
                    record.get("page_id")
                    or record.get("url")
                    or record.get("title")
                    or ""
                )
                if not key:
                    continue
                scores[key] += 1.0 / (RRF_K + rank)
                target = merged.setdefault(key, {})
                if not target:
                    target.update(record)
                    target.setdefault("vector_rank", None)
                    target.setdefault("vector_score", None)
                    target.setdefault("bm25_rank", None)
                    target.setdefault("bm25_score", None)
                if source == "vector":
                    target["vector_rank"] = rank
                    target["vector_score"] = record.get("vector_score")
                else:
                    target["bm25_rank"] = rank
                    target["bm25_score"] = record.get("bm25_score")

        fused = list(merged.values())
        for record in fused:
            key = str(
                record.get("page_id")
                or record.get("url")
                or record.get("title")
                or ""
            )
            record["rrf_score"] = round(scores[key], 6)
            record["score"] = record["rrf_score"]
        fused.sort(key=lambda record: record["rrf_score"], reverse=True)
        return fused

    @staticmethod
    def _rerank_text(record: dict[str, Any]) -> str:
        title = record.get("title_clean") or clean_title(record.get("title") or "")
        answer_text = record.get("answer_text") or ""
        return f"{title}\n{answer_text[:1500]}".strip()

    def _rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        scores = self.reranker.score(
            query,
            [self._rerank_text(record) for record in candidates],
        )
        reranked: list[dict[str, Any]] = []
        for record, score in zip(candidates, scores):
            item = dict(record)
            item["rerank_score"] = round(float(score), 6)
            item["score"] = item["rerank_score"]
            reranked.append(item)
        reranked.sort(key=lambda record: record["score"], reverse=True)
        return reranked[:top_k]

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        product: str | None = None,
    ) -> list[dict[str, Any]]:
        query = clean_title(query)
        if not query:
            return []
        top_k = max(1, min(int(top_k or DEFAULT_TOP_K), 50))
        vector_records = self._vector_search(
            query,
            top_k=max(VECTOR_CANDIDATES, top_k),
            product=product,
        )
        bm25_records = self._bm25_search(
            query,
            top_k=max(BM25_CANDIDATES, top_k),
            product=product,
        )
        fused = self._rrf_fuse(vector_records, bm25_records)
        if not fused:
            return []
        return self._rerank(
            query,
            fused[: max(RERANK_CANDIDATES, top_k)],
            top_k,
        )

    @staticmethod
    def _payload_to_record(
        payload: dict[str, Any],
        point_id: Any = None,
    ) -> dict[str, Any]:
        tags = payload.get("product_tags")
        if not isinstance(tags, list):
            tags = [str(tags)] if tags else []
        return {
            "page_id": str(payload.get("page_id") or point_id or ""),
            "score": 0.0,
            "title": payload.get("title") or "",
            "title_clean": payload.get("title_clean") or "",
            "url": payload.get("url") or "",
            "product_family": payload.get("product_family") or "",
            "product_line": payload.get("product_line") or "",
            "product_tags": [str(tag) for tag in tags],
            "path": payload.get("path") or [],
            "answer_text": payload.get("answer_text") or "",
        }

    @classmethod
    def _hit_to_record(cls, hit: dict[str, Any]) -> dict[str, Any]:
        record = cls._payload_to_record(hit.get("payload") or {}, hit.get("id"))
        record["score"] = round(float(hit.get("score") or 0.0), 6)
        return record



_SEARCHER: KnowledgeSearcher | None = None
_SEARCHER_LOCK = threading.Lock()


def get_searcher() -> KnowledgeSearcher:
    global _SEARCHER
    if _SEARCHER is None:
        with _SEARCHER_LOCK:
            if _SEARCHER is None:
                _SEARCHER = KnowledgeSearcher()
    return _SEARCHER


@tool
def search_knowledge(
    query: str,
    top_k: int = 5,
    product: str | None = None,
    doc_type: str | None = None,
) -> str:
    """Hybrid search over the ZWsoft technical knowledge base.

    Runs BM25 and vector retrieval, fuses candidates with RRF, then reranks
    the top candidates with a cross-encoder.

    Args:
        query: Natural-language or keyword query. Required.
        top_k: Number of final results to return. Defaults to 5.
        product: Optional product filter. Matched across product_family,
            product_line, and product_tags. Examples: "ZWCAD", "中望CAD",
            "ZWCAD机械版", "ZW3D", "ZWSIM".
        doc_type: Reserved for future use. Accepted but currently ignored
            because the Qdrant payload has no doc_type field.

    Returns:
        A JSON array string. Each item contains page_id, score, title,
        title_clean, url, product metadata, path, answer_text, and retrieval
        diagnostics such as vector_score, bm25_score, rrf_score, and
        rerank_score.
    """
    del doc_type
    results = get_searcher().search(query=query, top_k=top_k, product=product)
    return json.dumps(results, ensure_ascii=False)

