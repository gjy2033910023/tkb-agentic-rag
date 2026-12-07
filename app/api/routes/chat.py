"""Chat route."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import current_user
from app.api.schemas.chat import ChatRequest, ChatResponse
from app.services import chat_service
from app.services.conversation_service import ConversationNotFound

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    user: dict[str, Any] = Depends(current_user),
) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")
    try:
        result = chat_service.ask(
            user_id=user["id"],
            conversation_id=payload.conversation_id,
            question=question,
            max_searches=payload.max_searches,
            check_faithfulness=payload.check_faithfulness,
        )
    except ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc
    return ChatResponse(**result)
