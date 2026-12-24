from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..memory.database import MemoryDB
from ..memory.manager import MemoryManager


@dataclass
class AssistantResponse:
    text: str
    conversation_id: str
    model_id: str
    provider: str
    latency_ms: float = 0.0
    used_memory: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    fallback: bool = False


class ContextBuilder:
    """Builds provider-agnostic chat messages from bounded history and context."""

    IDENTITY = (
        "You are VEYRA, a transparent personal AI assistant. Never claim to be GPT-4, "
        "ChatGPT, or any model you are not. If context is missing or uncertain, say so "
        "instead of inventing facts, citations, or tool results."
    )

    def __init__(self, max_messages: int = 12, max_context_chars: int = 8000) -> None:
        self.max_messages = max_messages
        self.max_context_chars = max_context_chars

    def build(
        self,
        user_text: str,
        history: list[tuple[str, str]],
        memory_block: str = "",
        retrieval_block: str = "",
        safety_notice: str = "",
    ) -> list[dict[str, str]]:
        system_parts = [self.IDENTITY]
        if safety_notice:
            system_parts.append(safety_notice)
        if memory_block:
            system_parts.append(memory_block)
        if retrieval_block:
            system_parts.append(retrieval_block)
        messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
        budget = self.max_context_chars
        selected: list[dict[str, str]] = []
        for role, content in reversed(history[-self.max_messages :]):
            if role not in {"user", "assistant"}:
                continue
            if len(content) > budget and selected:
                continue
            budget -= len(content)
            selected.append({"role": role, "content": content})
            if budget <= 0:
                break
        messages.extend(reversed(selected))
        messages.append({"role": "user", "content": user_text})
        return messages
