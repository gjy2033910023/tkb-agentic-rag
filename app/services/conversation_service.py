"""Conversation listing and retrieval."""

from __future__ import annotations

from typing import Any

from app.repositories import conversations


class ConversationNotFound(Exception):
    pass


def list_for_user(user_id: int) -> list[dict[str, Any]]:
    return conversations.list_conversations(user_id)


def get_detail(user_id: int, conversation_id: int) -> dict[str, Any]:
    conversation = conversations.get_conversation(user_id, conversation_id)
    if conversation is None:
        raise ConversationNotFound
    return {
        "conversation": conversation,
        "messages": conversations.list_messages(conversation_id),
    }


def delete(user_id: int, conversation_id: int) -> None:
    if not conversations.delete_conversation(user_id, conversation_id):
        raise ConversationNotFound
