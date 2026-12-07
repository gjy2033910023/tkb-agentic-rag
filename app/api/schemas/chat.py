"""Request and response models for chat."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    conversation_id: int | None = Field(default=None, ge=1)
    max_searches: int | None = Field(default=None, ge=1, le=20)
    check_faithfulness: bool | None = None


class ChatResponse(BaseModel):
    answer: str
    elapsed_seconds: float
    conversation_id: int
    title: str
