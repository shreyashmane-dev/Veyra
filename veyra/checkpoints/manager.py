from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import torch

from ..config.model_config import ModelConfig
from ..config.training_config import TrainingConfig
from ..model.model import VeyraLM


class CheckpointManager:
    """Manages atomic saving, loading, inspection, and resumption of VEYRA-LM checkpoints."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_payload(
        path: Path,
        map_location: torch.device | str = "cpu",
        allow_unsafe_pickle: bool = False,
    ) -> Any:
        try:
            return torch.load(path, map_location=map_location, weights_only=True)
        except Exception as safe_exc:
            if not allow_unsafe_pickle:
                raise ValueError(
                    f"Checkpoint {path} could not be loaded with weights_only=True. "
                    "Only load checkpoints from trusted sources; pass allow_unsafe_pickle=True "
                    "explicitly to load legacy trusted checkpoint pickles."
                ) from safe_exc
            return torch.load(path, map_location=map_location, weights_only=False)

    def save_checkpoint(
        self,
        model: VeyraLM,
        optimizer: torch.optim.Optimizer | None,
        step: int,
        loss: float,
        model_config: ModelConfig,
        training_config: TrainingConfig | None = None,
        tag: str | None = None,
        max_to_keep: int = 2,
        extra: dict[str, Any] | None = None,
        include_rng_state: bool = True,
    ) -> Path:
        """Atomically saves a training checkpoint and prunes older step checkpoints."""
        checkpoint_name = tag or f"step_{step:07d}.pt"
        target_path = self.checkpoint_dir / checkpoint_name
        tmp_path = self.checkpoint_dir / f".tmp_{checkpoint_name}"

        payload: dict[str, Any] = {
            "format_version": 2,
            "step": step,
            "loss": float(loss),
            "perplexity": float(torch.exp(torch.tensor(min(float(loss), 50.0))).item()),
            "model_config": model_config.to_dict(),
            "training_config": training_config.to_dict() if training_config else None,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        if include_rng_state:
            payload["rng_state"] = torch.get_rng_state()
            if torch.cuda.is_available():
                payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        if extra:
            payload.update(extra)

        torch.save(payload, tmp_path)
        if target_path.exists():
            target_path.unlink()
        tmp_path.rename(target_path)

        meta_path = self.checkpoint_dir / f"{target_path.stem}_meta.json"
        meta = {
            "step": step,
            "loss": round(float(loss), 4),
            "perplexity": round(payload["perplexity"], 2),
            "model_name": model_config.model_name,
            "vocab_size": model_config.vocab_size,
            "context_length": model_config.context_length,
            "hidden_size": model_config.hidden_size,
            "num_layers": model_config.num_layers,
            "total_parameters": model.get_num_params(),
            "saved_at": payload["saved_at"],
            "checkpoint_file": str(target_path.name),
        }
        if extra:
            for key in ("best_val_loss", "val_loss", "train_loss", "run_name"):
                if key in extra:
                    meta[key] = extra[key]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        if tag is None and max_to_keep > 0:
            self._prune_old_step_checkpoints(max_to_keep=max_to_keep)

        return target_path

    def _prune_old_step_checkpoints(self, max_to_keep: int) -> None:
        """Keeps only the most recent N step_*.pt checkpoints, deleting older ones."""
        step_files = sorted(self.checkpoint_dir.glob("step_*.pt"))
        if len(step_files) > max_to_keep:
            for old_pt in step_files[:-max_to_keep]:
                try:
                    old_pt.unlink(missing_ok=True)
                    meta_f = self.checkpoint_dir / f"{old_pt.stem}_meta.json"
                    meta_f.unlink(missing_ok=True)
                except OSError:
                    pass

    def export_inference_model(
        self,
        model: VeyraLM,
        model_config: ModelConfig,
        export_path: str | Path,
        precision: str = "float16",
    ) -> Path:
        """Exports clean inference weights stripped of optimizer state."""
        out = Path(export_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        target_dtype = (
            torch.float16
            if precision == "float16"
            else (torch.bfloat16 if precision == "bfloat16" else torch.float32)
        )
        state_dict = {}
        for k, v in model.state_dict().items():
            if torch.is_floating_point(v):
                state_dict[k] = v.to(dtype=target_dtype, device="cpu")
            else:
                state_dict[k] = v.cpu()

        payload = {
            "format_version": 2,
            "model_config": model_config.to_dict(),
            "model_state_dict": state_dict,
            "precision": precision,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "total_parameters": model.get_num_params(),
            "type": "inference_export",
        }
        tmp = out.parent / f".tmp_{out.name}"
        torch.save(payload, tmp)
        if out.exists():
            out.unlink()
        tmp.rename(out)
        return out

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: torch.device | str = "cpu",
        allow_unsafe_pickle: bool = False,
    ) -> tuple[VeyraLM, dict[str, Any]]:
        """Loads a checkpoint into a newly constructed VeyraLM model."""
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")

        payload = cls._load_payload(p, map_location=device, allow_unsafe_pickle=allow_unsafe_pickle)
        if isinstance(payload, dict) and "model_config" in payload:
            config = ModelConfig.from_dict(payload["model_config"])
        elif (p.parent / "model_config.yaml").exists():
            config = ModelConfig.from_yaml(p.parent / "model_config.yaml")
        else:
            raise ValueError(f"Could not find model_config in {p} or adjacent model_config.yaml")

        if "instruct" in str(p).lower() or "instruct" in p.parent.name.lower():
            config.is_instruct = True

        model = VeyraLM(config)
        if isinstance(payload, dict):
            state_dict = payload.get("model_state_dict", payload)
        else:
            state_dict = payload
        model.load_state_dict(state_dict)
        model.to(device)

        return model, payload if isinstance(payload, dict) else {"model_state_dict": payload}

    def list_checkpoints(self) -> list[dict[str, Any]]:
        """Lists all available checkpoints in the managed directory."""
        results: list[dict[str, Any]] = []
        for pt_file in sorted(self.checkpoint_dir.glob("*.pt")):
            meta_file = self.checkpoint_dir / f"{pt_file.stem}_meta.json"
            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                results.append(meta)
            else:
                results.append(
                    {
                        "checkpoint_file": pt_file.name,
                        "size_mb": round(pt_file.stat().st_size / (1024 * 1024), 2),
                        "modified": datetime.fromtimestamp(pt_file.stat().st_mtime).isoformat(),
                    }
                )
        return results

    @staticmethod
    def inspect_checkpoint(
        checkpoint_path: str | Path,
        allow_unsafe_pickle: bool = False,
    ) -> dict[str, Any]:
        """Inspects checkpoint metadata and architecture without full model initialization."""
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        payload = CheckpointManager._load_payload(
            p, map_location="cpu", allow_unsafe_pickle=allow_unsafe_pickle
        )
        cfg_dict = payload.get("model_config", {}) if isinstance(payload, dict) else {}
        config = ModelConfig(**cfg_dict) if cfg_dict else None
        return {
            "path": str(p.resolve()),
            "format_version": payload.get("format_version", 1) if isinstance(payload, dict) else 1,
            "step": payload.get("step", 0) if isinstance(payload, dict) else 0,
            "loss": payload.get("loss") if isinstance(payload, dict) else None,
            "perplexity": payload.get("perplexity") if isinstance(payload, dict) else None,
            "saved_at": payload.get("saved_at") if isinstance(payload, dict) else None,
            "model_config": cfg_dict,
            "calculated_parameters": config.calculate_parameter_count() if config else None,
            "type": payload.get("type", "training_or_inference") if isinstance(payload, dict) else "unknown",
        }
