from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


class ProviderError(RuntimeError):
    """Base error for model provider failures."""


class ProviderUnavailableError(ProviderError):
    """The provider cannot be used in this environment (missing dependency/key/hardware)."""


@dataclass
class ModelInfo:
    id: str
    name: str
    provider: str
    kind: str = "chat"  # chat | base | starter
    local: bool = True
    available: bool = False
    reason: str = ""
    description: str = ""
    context_length: int | None = None
    requires_credentials: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationResult:
    text: str
    model_id: str
    provider: str
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelProvider(ABC):
    """Uniform interface implemented by local, Hugging Face and remote providers."""

    provider_name = "base"
    model_id = "unknown"

    @abstractmethod
    def info(self) -> ModelInfo:
        raise NotImplementedError

    def load(self) -> None:
        """Lazily load weights/resources. Safe to call multiple times."""

    def unload(self) -> None:
        """Release loaded resources."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        raise NotImplementedError
