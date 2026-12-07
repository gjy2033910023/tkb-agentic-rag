"""Text normalization shared by ingestion and retrieval."""

from __future__ import annotations


def clean_title(title: str) -> str:
    return title.replace("★", "").strip()
