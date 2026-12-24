from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import Any, Callable

from .base import GenerationResult, ModelInfo, ModelProvider, ProviderError, ProviderUnavailableError


def _split_messages(messages: list[dict[str, str]]) -> tuple[str, list[tuple[str, str]]]:
    last_user = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            last_user = str(message.get("content", ""))
            break
    pairs = [
        (str(m.get("role", "user")), str(m.get("content", "")))
        for m in messages
        if m.get("role") in {"user", "assistant"}
    ]
    if pairs and pairs[-1][0] == "user":
        pairs = pairs[:-1]
    return last_user, pairs


class StarterProvider(ModelProvider):
    """Deterministic offline fallback. It never claims to be a trained neural model."""

    provider_name = "starter"
    model_id = "veyra-starter"

    def __init__(self, engine: Any, model_id: str = "veyra-starter") -> None:
        self.engine = engine
        self.model_id = model_id

    def info(self) -> ModelInfo:
        return ModelInfo(
            id=self.model_id,
            name="VEYRA starter (deterministic fallback)",
            provider=self.provider_name,
            kind="starter",
            local=True,
            available=True,
            reason="No language model connected; deterministic fallback is active.",
            description="Memory-search fallback used only when no trained/local/remote model is configured.",
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        user_text, pairs = _split_messages(messages)
        start = time.perf_counter()
        text = self.engine.generate(user_text, pairs)
        if callback is not None:
            callback(text)
        return GenerationResult(
            text=text,
            model_id=self.model_id,
            provider=self.provider_name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            fallback=True,
        )


class VeyraLocalProvider(ModelProvider):
    """Custom VEYRA-LM / VEYRA-Instruct checkpoint loaded through the in-repo Transformer."""

    provider_name = "veyra_local"

    def __init__(
        self,
        model_id: str,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        name: str | None = None,
        kind: str = "chat",
        device: str = "auto",
        max_new_tokens: int = 256,
        temperature: float = 0.4,
    ) -> None:
        self.model_id = model_id
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.name = name or model_id
        self.kind = kind
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._engine: Any = None

    def _missing_reason(self) -> str:
        if not self.checkpoint_path.exists():
            return f"checkpoint not found: {self.checkpoint_path}"
        if not self.tokenizer_path.exists():
            return f"tokenizer not found: {self.tokenizer_path}"
        return ""

    def info(self) -> ModelInfo:
        reason = self._missing_reason()
        meta: dict[str, Any] = {
            "checkpoint": str(self.checkpoint_path),
            "tokenizer": str(self.tokenizer_path),
        }
        if not reason:
            try:
                import torch

                meta["cuda_available"] = bool(torch.cuda.is_available())
            except Exception:
                pass
        return ModelInfo(
            id=self.model_id,
            name=self.name,
            provider=self.provider_name,
            kind=self.kind,
            local=True,
            available=not reason,
            reason=reason or "checkpoint and tokenizer present",
            description="Self-trained VEYRA Transformer checkpoint.",
            metadata=meta,
        )

    def load(self) -> None:
        if self._engine is not None:
            return
        reason = self._missing_reason()
        if reason:
            raise ProviderUnavailableError(reason)
        from ..inference.engine import VeyraInferenceEngine

        self._engine = VeyraInferenceEngine.from_checkpoint(
            self.checkpoint_path,
            self.tokenizer_path,
            device=self.device,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )

    def unload(self) -> None:
        self._engine = None

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        self.load()
        assert self._engine is not None
        user_text, pairs = _split_messages(messages)
        start = time.perf_counter()
        text = self._engine.generate(
            user_text,
            pairs,
            callback=callback,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        return GenerationResult(
            text=text,
            model_id=self.model_id,
            provider=self.provider_name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )


class HuggingFaceProvider(ModelProvider):
    """Optional local Hugging Face Transformers provider with optional PEFT adapter.

    Requires the ``finetune`` extra. Loading a real model may download weights
    from Hugging Face Hub, which is never done during tests by default.
    """

    provider_name = "huggingface"

    def __init__(
        self,
        model_id: str,
        model_name: str,
        display_name: str | None = None,
        device: str = "auto",
        adapter_path: str | None = None,
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        kind: str = "chat",
    ) -> None:
        self.model_id = model_id
        self.model_name = model_name
        self.display_name = display_name or model_id
        self.device = device
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit
        self.trust_remote_code = trust_remote_code
        self.kind = kind
        self._model: Any = None
        self._tokenizer: Any = None

    def info(self) -> ModelInfo:
        missing = [name for name in ("transformers", "torch") if importlib.util.find_spec(name) is None]
        reason = ""
        if missing:
            reason = "missing packages: " + ", ".join(missing) + " (install: pip install -e '.[finetune]')"
        elif self.adapter_path and importlib.util.find_spec("peft") is None:
            reason = "adapter configured but 'peft' is not installed"
        return ModelInfo(
            id=self.model_id,
            name=self.display_name,
            provider=self.provider_name,
            kind=self.kind,
            local=True,
            available=not reason,
            reason=reason or "transformers available; weights are downloaded/loaded on first use if absent locally",
            description="Pretrained Hugging Face base/instruct model executed locally with Transformers.",
            metadata={
                "model_name": self.model_name,
                "adapter_path": self.adapter_path,
                "load_in_4bit": self.load_in_4bit,
            },
        )

    def load(self) -> None:
        if self._model is not None:
            return
        info = self.info()
        if not info.available:
            raise ProviderUnavailableError(info.reason)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.device
        kwargs: dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.load_in_4bit:
            if device == "cpu":
                raise ProviderUnavailableError("4-bit loading requires a CUDA GPU in this implementation")
            kwargs["load_in_4bit"] = True
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=self.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if not self.load_in_4bit:
            model.to(device)
        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        self.load()
        import torch

        tokenizer = self._tokenizer
        model = self._model
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
        inputs = tokenizer(prompt, return_tensors="pt")
        if getattr(self, "_device", "cpu") != "auto":
            try:
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
            except Exception:
                pass
        start = time.perf_counter()
        do_sample = temperature > 1e-5
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        if callback is not None:
            callback(text)
        return GenerationResult(
            text=text,
            model_id=self.model_id,
            provider=self.provider_name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            completion_tokens=int(generated.shape[-1]) if hasattr(generated, "shape") else None,
        )


class OpenAICompatibleProvider(ModelProvider):
    """Remote chat-completions provider using only the Python standard library.

    The API key is read from an environment variable named in configuration.
    It is never logged or stored. A custom ``transport`` can be injected for
    offline tests.
    """

    provider_name = "openai_compatible"

    def __init__(
        self,
        model_id: str,
        model_name: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "VEYRA_API_KEY",
        requires_api_key: bool = True,
        display_name: str | None = None,
        timeout: float = 60.0,
        transport: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
        kind: str = "chat",
    ) -> None:
        self.model_id = model_id
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.requires_api_key = requires_api_key
        self.display_name = display_name or model_id
        self.timeout = timeout
        self.transport = transport
        self.kind = kind

    def _api_key(self) -> str:
        import os

        return os.environ.get(self.api_key_env, "")

    def info(self) -> ModelInfo:
        import os

        reason = ""
        if self.requires_api_key and not self._api_key():
            reason = f"environment variable {self.api_key_env} is not set"
        elif not self.base_url:
            reason = "base_url is empty"
        return ModelInfo(
            id=self.model_id,
            name=self.display_name,
            provider=self.provider_name,
            kind=self.kind,
            local=False,
            available=not reason,
            reason=reason or "endpoint configured; network access is not verified until a request is sent",
            description="Remote OpenAI-compatible chat-completions provider.",
            requires_credentials=self.requires_api_key,
            metadata={"base_url": self.base_url, "model_name": self.model_name, "api_key_env": self.api_key_env},
        )

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        if self.transport is not None:
            return self.transport(url, headers, payload, timeout)
        import json
        import urllib.error
        import urllib.request

        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise ProviderError(f"Provider HTTP {exc.code}: {body}") from exc
        except Exception as exc:
            raise ProviderError(f"Provider request failed: {exc}") from exc

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        info = self.info()
        if not info.available:
            raise ProviderUnavailableError(info.reason)
        headers = {"Content-Type": "application/json"}
        if self._api_key():
            headers["Authorization"] = f"Bearer {self._api_key()}"
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        start = time.perf_counter()
        try:
            data = self._post(self.base_url + "/chat/completions", headers, payload, self.timeout)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(str(exc)) from exc
        try:
            text = str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("Malformed provider response: missing choices[0].message.content") from exc
        if callback is not None:
            callback(text)
        usage = data.get("usage") or {}
        return GenerationResult(
            text=text,
            model_id=self.model_id,
            provider=self.provider_name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            usage=usage,
        )
