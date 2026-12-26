from __future__ import annotations

import os
from pathlib import Path
import sys

from .assistant.engine import AssistantEngine
from .core.state import CognitiveState
from .knowledge.retrieval import RetrievalEngine
from .memory.database import MemoryDB
from .model.interface import LanguageEngine
from .model.starter import StarterLanguageEngine
from .providers import ModelProvider, ModelRegistry, ProviderError, StarterProvider, VeyraLocalProvider
from .security.permissions import SecurityGuard
from .tools.registry import ToolRegistry


# ANSI Terminal Colors
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[38;2;16;163;127m"
CYAN = "\033[38;2;56;189;248m"
DIM = "\033[38;2;140;140;140m"
WHITE = "\033[38;2;240;240;240m"
PURPLE = "\033[38;2;192;132;252m"

PROVIDER_CONFIG = Path("configs/providers.yaml")
LOCAL_PRIORITY = [
    "veyra-instruct-350m",
    "veyra-instruct",
    "veyra-lm-350m",
    "veyra-lm",
    "veyra-lm-tiny",
    "qwen2.5-0.5b-veyra-adapter",
    "qwen2.5-0.5b-instruct",
    "starter",
]


def _config_path() -> Path:
    env = os.environ.get("VEYRA_PROVIDERS_CONFIG")
    if env:
        return Path(env)
    if PROVIDER_CONFIG.exists():
        return PROVIDER_CONFIG
    return Path(__file__).resolve().parents[1] / "configs" / "providers.yaml"


def get_model_registry(memory: MemoryDB) -> ModelRegistry:
    """Loads provider specs without making any network requests."""
    config = _config_path()
    if config.exists():
        return ModelRegistry.from_config(config, memory=memory)
    registry = ModelRegistry(memory=memory)
    from .providers.registry import ProviderSpec

    registry.register(ProviderSpec(id="starter", name="VEYRA starter (offline fallback)", provider="starter", kind="starter"))
    return registry


def _load_available_local(registry: ModelRegistry) -> ModelProvider | None:
    requested = os.environ.get("VEYRA_MODEL_ID")
    if requested:
        try:
            provider = registry.load(requested)
            return provider
        except Exception:
            return None
    for model_id in LOCAL_PRIORITY:
        try:
            if model_id not in registry._specs:
                continue
            if not registry.info(model_id).available:
                continue
            return registry.load(model_id)
        except Exception:
            continue
    return None


def get_active_engine(memory: MemoryDB) -> tuple[LanguageEngine, str, str]:
    """Compatibility API returning a LanguageEngine plus honest engine/weight descriptions.

    New code should prefer :func:`get_provider` / :func:`create_assistant`.
    """
    registry = get_model_registry(memory)
    provider = _load_available_local(registry)
    if provider is None:
        starter = StarterProvider(StarterLanguageEngine(memory))
        return StarterLanguageEngine(memory), starter.info().name, "No trained checkpoint connected; deterministic fallback"

    if isinstance(provider, VeyraLocalProvider):
        engine = provider._engine
        if engine is not None:
            cfg = engine.model.config
            tag = "VEYRA-INSTRUCT" if provider.kind == "chat" else "VEYRA-LM"
            model_name = getattr(cfg, "model_name", provider.model_id)
            return engine, f"{tag} ({model_name})", f"{provider.checkpoint_path} ({engine.model.get_num_params():,} params)"

    if isinstance(provider, StarterProvider):
        info = provider.info()
        return provider.engine, info.name, info.reason

    # Other provider types: expose their underlying engine if available so legacy
    # callers still receive a LanguageEngine, otherwise fall back honestly.
    engine = getattr(provider, "engine", None)
    if engine is not None:
        return engine, provider.info().name, provider.info().reason

    starter = StarterLanguageEngine(memory)
    return starter, "Starter Engine", "Configured model is not a LanguageEngine; deterministic fallback active"


def create_assistant(
    memory: MemoryDB,
    retrieval: RetrievalEngine | None = None,
    state: CognitiveState | None = None,
    model_id: str | None = None,
    workspace_root: Path | None = None,
    approval_callback=None,
) -> tuple[AssistantEngine, ModelRegistry, ModelProvider]:
    registry = get_model_registry(memory)

    def _starter_provider() -> ModelProvider:
        if "starter" in registry._specs:
            try:
                return registry.load("starter")
            except Exception:
                pass
        return StarterProvider(StarterLanguageEngine(memory))

    provider: ModelProvider | None = None
    if model_id:
        provider = registry.load(model_id)
    else:
        provider = _load_available_local(registry)
    if provider is None:
        provider = _starter_provider()
    fallback = _starter_provider() if provider.info().provider != "starter" else None

    guard = SecurityGuard(approval_callback=approval_callback, auto_approve_safe=True)
    tools = ToolRegistry(guard, workspace_root=workspace_root)
    assistant = AssistantEngine(
        provider=provider,
        memory=memory,
        state=state or CognitiveState(),
        tools=tools,
        retrieval=retrieval,
        fallback_provider=fallback,
    )
    return assistant, registry, provider


def make_banner(engine_desc: str, model_desc: str) -> str:
    return f"""{GREEN}╭─────────────────────────────────────────────────────────────╮
│ {BOLD}VEYRA — Personal AI Assistant{RESET}{GREEN}                              │
├─────────────────────────────────────────────────────────────┤
│ {WHITE}Engine   : {engine_desc[:48]:<48}{GREEN}│
│ {WHITE}Weights  : {model_desc[:48]:<48}{GREEN}│
│ {WHITE}Session  : Local SQLite memory + optional knowledge/RAG  {GREEN}│
│ {WHITE}Web UI   : Run run_web_ui.bat or python -m veyra.web_ui      {GREEN}│
╰─────────────────────────────────────────────────────────────╯{RESET}"""


def main() -> None:
    root = Path.home() / ".veyra"
    root.mkdir(parents=True, exist_ok=True)
    memory = MemoryDB(root / "memory.db")
    retrieval = RetrievalEngine(root / "knowledge.db")
    state = CognitiveState()

    def approve(tool_name: str, level: str, arguments: dict) -> bool:
        preview = {k: (v if k != "content" else f"<{len(str(v))} chars>") for k, v in arguments.items()}
        try:
            answer = input(f"\n[approval] Allow {level} tool '{tool_name}' with {preview}? [y/N] ")
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in {"y", "yes"}

    assistant, _registry, _provider = create_assistant(
        memory,
        retrieval=retrieval,
        state=state,
        workspace_root=Path.cwd(),
        approval_callback=approve,
    )
    info = _provider.info()
    engine_desc = info.name
    model_desc = info.metadata.get("checkpoint") or info.metadata.get("model_name") or info.reason

    print(make_banner(engine_desc, model_desc))
    print(f"{DIM}Commands: /help, /model, /tools, /memory, /new, /status, /clear, /quit{RESET}\n")

    while True:
        try:
            print(f"\n{BOLD}{CYAN}You ❯ {RESET}", end="", flush=True)
            text = input().strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{GREEN}Veyra ❯ {RESET}Session closed.")
            break

        if not text:
            continue
        if text == "/quit":
            print(f"{GREEN}Veyra ❯ {RESET}Goodbye.")
            break

        print(f"{BOLD}{GREEN}Veyra ❯ {RESET}", end="", flush=True)
        streamed = [False]

        def on_stream(piece: str) -> None:
            streamed[0] = True
            print(piece, end="", flush=True)

        response = assistant.handle(text, stream_callback=on_stream)
        if not streamed[0]:
            if response:
                print(response)
        else:
            print()


if __name__ == "__main__":
    main()
