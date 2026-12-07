"""Conversation listing, detail, and deletion routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import current_user
from app.services import conversation_service

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("")
def list_conversations(
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    return {"conversations": conversation_service.list_for_user(user["id"])}


@router.get("/{conversation_id}")
def get_conversation(
    conversation_id: int,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, Any]:
    try:
        return conversation_service.get_detail(user["id"], conversation_id)
    except conversation_service.ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc


@router.delete("/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    user: dict[str, Any] = Depends(current_user),
) -> dict[str, bool]:
    try:
        conversation_service.delete(user["id"], conversation_id)
    except conversation_service.ConversationNotFound as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    return {"ok": True}
