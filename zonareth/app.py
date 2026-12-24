"""Legacy entry point alias.

Kept only so older scripts/tests that imported ``zonareth.app`` keep working.
It reports checkpoint paths that use the old ``zonareth_`` prefix when asked,
but delegates every implementation detail to ``veyra.app``.
"""
from __future__ import annotations

from pathlib import Path

from veyra.app import get_active_engine as _veyra_get_active_engine
from veyra.app import make_banner, main
from veyra.core.cognitive import CognitiveCore
from veyra.core.state import CognitiveState
from veyra.memory.database import MemoryDB

__all__ = ["get_active_engine", "make_banner", "main", "CognitiveCore", "CognitiveState", "MemoryDB"]


def get_active_engine(memory: MemoryDB):
    """Legacy wrapper: loads legacy ``zonareth_*`` checkpoints when present."""
    legacy = [
        ("checkpoints/zonareth_instruct_125m/model.pt", "checkpoints/zonareth_instruct_125m/tokenizer"),
        ("checkpoints/zonareth_125m/best.pt", "data/tokenizer"),
        ("checkpoints/zonareth_125m/model.pt", "checkpoints/zonareth_125m/tokenizer"),
        ("checkpoints/zonareth_tiny/latest.pt", "data/tokenizer"),
    ]
    if any(Path(c).exists() and Path(t).exists() for c, t in legacy):
        # Prefer the legacy paths by temporarily checking them through the
        # canonical loader while keeping the reporting tag honest.
        from veyra.inference.engine import VeyraInferenceEngine
        from veyra.model.starter import StarterLanguageEngine

        for ckpt_path, tok_path in legacy:
            if Path(ckpt_path).exists() and Path(tok_path).exists():
                try:
                    engine = VeyraInferenceEngine.from_checkpoint(ckpt_path, tok_path)
                    model_name = getattr(engine.model.config, "model_name", "125m")
                    params = engine.model.get_num_params()
                    return engine, f"ZONARETH-LEGACY ({model_name})", f"{ckpt_path} ({params:,} params)"
                except Exception:
                    continue
        return StarterLanguageEngine(memory), "Starter Engine", "ZONARETH-LEGACY slot ready"
    return _veyra_get_active_engine(memory)


if __name__ == "__main__":
    main()
