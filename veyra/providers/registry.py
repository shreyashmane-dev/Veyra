from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from typing import Any

import yaml

from .base import ModelInfo, ModelProvider, ProviderError, ProviderUnavailableError
from .local import (
    HuggingFaceProvider,
    OpenAICompatibleProvider,
    StarterProvider,
    VeyraLocalProvider,
)


def _expand_env(value: Any) -> Any:
    """Expands ``${VAR}`` and ``${VAR:-default}`` placeholders in config strings."""
    import os
    import re

    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            default = match.group(2) or ""
            return os.environ.get(name, default)

        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}", replace, value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


@dataclass
class ProviderSpec:
    id: str
    name: str
    provider: str = "auto"  # auto | starter | veyra_local | huggingface | openai_compatible
    model: str = ""
    checkpoint: str | None = None
    tokenizer: str | None = None
    device: str = "auto"
    base_url: str | None = None
    api_key_env: str = "VEYRA_API_KEY"
    requires_api_key: bool = True
    adapter_path: str | None = None
    load_in_4bit: bool = False
    trust_remote_code: bool = False
    kind: str = "chat"
    description: str = ""
    max_new_tokens: int = 256
    temperature: float = 0.7
    extra: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Config-driven registry for local, Hugging Face and remote model providers."""

    def __init__(self, memory: Any = None) -> None:
        self.memory = memory
        self._specs: dict[str, ProviderSpec] = {}
        self._loaded: dict[str, ModelProvider] = {}
        self.active_id: str | None = None

    @classmethod
    def from_config(cls, config_path: str | Path, memory: Any = None) -> "ModelRegistry":
        registry = cls(memory=memory)
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Provider config not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        models = data.get("models", [])
        if not isinstance(models, list):
            raise ValueError("Provider config 'models' must be a list")
        seen: set[str] = set()
        for raw in models:
            if not isinstance(raw, dict):
                raise ValueError("Each model entry must be a mapping")
            raw = _expand_env(raw)
            known = set(ProviderSpec.__dataclass_fields__) - {"extra"}
            extra = {k: v for k, v in raw.items() if k not in known}
            spec = ProviderSpec(**{k: v for k, v in raw.items() if k in known}, extra=extra)
            if not spec.id:
                raise ValueError("Provider entry requires a non-empty 'id'")
            if spec.id in seen:
                raise ValueError(f"Duplicate provider id: {spec.id}")
            seen.add(spec.id)
            registry.register(spec)
        default = data.get("default_model")
        if default and default != "auto" and default in registry._specs:
            registry.active_id = default
        return registry

    def register(self, spec: ProviderSpec) -> None:
        self._specs[spec.id] = spec

    def specs(self) -> list[ProviderSpec]:
        return list(self._specs.values())

    def get_spec(self, model_id: str) -> ProviderSpec:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model id: {model_id}")
        return self._specs[model_id]

    def _make_provider(self, spec: ProviderSpec) -> ModelProvider:
        provider = spec.provider
        if provider == "auto":
            if spec.checkpoint:
                provider = "veyra_local"
            elif spec.base_url:
                provider = "openai_compatible"
            elif spec.model:
                provider = "huggingface"
            else:
                provider = "starter"
        if provider == "starter":
            if self.memory is None:
                raise ProviderUnavailableError("starter provider requires a memory database")
            from ..model.starter import StarterLanguageEngine

            return StarterProvider(StarterLanguageEngine(self.memory), model_id=spec.id)
        if provider == "veyra_local":
            return VeyraLocalProvider(
                model_id=spec.id,
                checkpoint_path=spec.checkpoint or "",
                tokenizer_path=spec.tokenizer or "data/tokenizer",
                name=spec.name,
                kind=spec.kind,
                device=spec.device,
                max_new_tokens=spec.max_new_tokens,
                temperature=spec.temperature,
            )
        if provider == "huggingface":
            return HuggingFaceProvider(
                model_id=spec.id,
                model_name=spec.model,
                display_name=spec.name,
                device=spec.device,
                adapter_path=spec.adapter_path,
                load_in_4bit=spec.load_in_4bit,
                trust_remote_code=spec.trust_remote_code,
                kind=spec.kind,
            )
        if provider == "openai_compatible":
            return OpenAICompatibleProvider(
                model_id=spec.id,
                model_name=spec.model,
                base_url=spec.base_url or "https://api.openai.com/v1",
                api_key_env=spec.api_key_env,
                requires_api_key=spec.requires_api_key,
                display_name=spec.name,
                kind=spec.kind,
            )
        raise ProviderError(f"Unsupported provider type: {provider}")

    def info(self, model_id: str) -> ModelInfo:
        spec = self.get_spec(model_id)
        if model_id in self._loaded:
            return self._loaded[model_id].info()
        return self._make_provider(spec).info()

    def list_models(self) -> list[ModelInfo]:
        infos: list[ModelInfo] = []
        for spec_id in self._specs:
            try:
                info = self.info(spec_id)
            except Exception as exc:  # keep listing other models even if one config is bad
                info = ModelInfo(
                    id=spec_id,
                    name=self._specs[spec_id].name,
                    provider=self._specs[spec_id].provider,
                    available=False,
                    reason=str(exc),
                )
            info.metadata = {**info.metadata, "active": spec_id == self.active_id}
            infos.append(info)
        return infos

    def inspect_model(self, model_id: str) -> dict[str, Any]:
        spec = self.get_spec(model_id)
        return {
            "spec": spec.__dict__,
            "info": self.info(model_id).to_dict(),
            "loaded": model_id in self._loaded,
            "active": self.active_id == model_id,
        }

    def load(self, model_id: str) -> ModelProvider:
        spec = self.get_spec(model_id)
        if model_id in self._loaded:
            self.active_id = model_id
            return self._loaded[model_id]
        provider = self._make_provider(spec)
        provider.load()
        self._loaded[model_id] = provider
        self.active_id = model_id
        return provider

    def unload(self, model_id: str | None = None, fallback_to_starter: bool = False) -> None:
        target = model_id or self.active_id
        if target is None:
            return
        provider = self._loaded.pop(target, None)
        if provider is not None:
            provider.unload()
        if self.active_id == target:
            self.active_id = None
        if fallback_to_starter and "starter" in self._specs:
            self.load("starter")

    def active(self) -> ModelProvider | None:
        if self.active_id and self.active_id in self._loaded:
            return self._loaded[self.active_id]
        return None

    @staticmethod
    def dependency_report() -> dict[str, bool]:
        return {
            name: importlib.util.find_spec(name) is not None
            for name in ("torch", "transformers", "peft", "trl", "bitsandbytes", "datasets", "unsloth", "pypdf", "docx", "faiss")
        }

    def select_first_available(self, preferred: list[str] | None = None) -> ModelProvider | None:
        order = (preferred or []) + [spec.id for spec in self._specs.values()]
        seen: set[str] = set()
        for model_id in order:
            if model_id in seen or model_id not in self._specs:
                continue
            seen.add(model_id)
            try:
                if not self.info(model_id).available:
                    continue
                return self.load(model_id)
            except Exception:
                continue
        return None
