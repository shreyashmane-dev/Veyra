from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..memory.database import MemoryDB


@dataclass
class ContextWindow:
    messages: list[dict[str, str]] = field(default_factory=list)
    conversation_id: str | None = None
    truncated_messages: int = 0

    def as_pairs(self) -> list[tuple[str, str]]:
        return [(m["role"], m["content"]) for m in self.messages]


class ContextManager:
    """Builds a bounded conversation context window."""

    def __init__(self, max_messages: int = 12, max_chars: int = 8000) -> None:
        self.max_messages = max_messages
        self.max_chars = max_chars

    def build(self, messages: list[dict[str, Any]]) -> ContextWindow:
        selected: list[dict[str, str]] = []
        total_chars = 0
        truncated = 0
        for msg in reversed(messages):
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            if len(selected) >= self.max_messages:
                truncated += 1
                continue
            if not selected and len(content) > self.max_chars:
                # Always keep the latest message, bounded to the configured char budget.
                content = content[: self.max_chars]
            elif selected and total_chars + len(content) > self.max_chars:
                truncated += 1
                continue
            selected.append({"role": role, "content": content})
            total_chars += len(content)
        selected.reverse()
        return ContextWindow(messages=selected, truncated_messages=truncated)


class ConversationManager:
    """Manages conversation identities, persistent history and context windows."""

    def __init__(
        self,
        db: MemoryDB,
        max_context_messages: int = 12,
        max_context_chars: int = 8000,
    ) -> None:
        self.db = db
        self.context = ContextManager(max_context_messages, max_context_chars)

    def create(self, title: str | None = None) -> str:
        return self.db.create_conversation(title)

    def ensure(self, conversation_id: str | None = None, title: str | None = None) -> str:
        if conversation_id:
            if self.db.get_conversation(conversation_id) is None:
                self.db.create_conversation(title=title, conversation_id=conversation_id)
            return conversation_id
        return self.create(title)

    def list(self) -> list[dict[str, Any]]:
        return self.db.list_conversations()

    def clear(self, conversation_id: str | None = None) -> None:
        self.db.clear_messages(conversation_id)

    def delete(self, conversation_id: str) -> bool:
        return self.db.delete_conversation(conversation_id)

    def add_message(self, conversation_id: str, role: str, content: str) -> int:
        self.ensure(conversation_id)
        return self.db.add_message(role, content, conversation_id=conversation_id)

    def history(self, conversation_id: str, limit: int = 100) -> list[dict[str, Any]]:
        return self.db.message_records(conversation_id=conversation_id, limit=limit)

    def context_window(self, conversation_id: str, exclude_last_user: bool = True) -> ContextWindow:
        records = self.history(conversation_id)
        if exclude_last_user and records and records[-1].get("role") == "user":
            records = records[:-1]
        window = self.context.build(records)
        window.conversation_id = conversation_id
        return window

    def recent_pairs(self, conversation_id: str, limit: int = 12) -> list[tuple[str, str]]:
        return self.db.recent_messages(limit=limit, conversation_id=conversation_id)
