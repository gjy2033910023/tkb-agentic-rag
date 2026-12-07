"""Minimal Qdrant REST client used by ingestion."""

from __future__ import annotations

import sys
from typing import Any

import requests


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
