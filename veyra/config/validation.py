from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .dataset_config import DatasetMixConfig, DatasetSourceConfig
from .model_config import ModelConfig
from .training_config import TrainingConfig


class ConfigValidationError(ValueError):
    pass


class ConfigValidator:
    """Static validation for VEYRA YAML configuration files."""

    @staticmethod
    def _unknown_keys(data: dict[str, Any], cls: type) -> list[str]:
        allowed = set(getattr(cls, "__dataclass_fields__", {}))
        return sorted(set(data) - allowed)

    def validate_file(self, path: str | Path) -> dict[str, Any]:
        p = Path(path)
        result: dict[str, Any] = {"path": str(p), "valid": True, "kind": "unknown", "errors": [], "warnings": []}
        if not p.exists():
            result.update(valid=False, errors=[f"file not found: {p}"])
            return result
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except Exception as exc:
            result.update(valid=False, errors=[f"YAML parse error: {exc}"])
            return result
        if not isinstance(data, dict):
            result.update(valid=False, errors=["top-level YAML value must be a mapping"])
            return result

        name = p.name.lower()
        try:
            if "models" in data and isinstance(data.get("models"), list):
                result["kind"] = "providers"
                from ..providers.registry import ModelRegistry

                registry = ModelRegistry.from_config(p)
                for spec in registry.specs():
                    if spec.provider not in {"auto", "starter", "veyra_local", "huggingface", "openai_compatible"}:
                        result["errors"].append(f"model '{spec.id}' has unknown provider '{spec.provider}'")
                    if spec.provider in {"veyra_local", "auto"} and spec.checkpoint and not Path(spec.checkpoint).exists():
                        result["warnings"].append(f"model '{spec.id}' checkpoint not present yet: {spec.checkpoint}")
                    if spec.provider in {"huggingface", "auto"} and not spec.model:
                        result["errors"].append(f"model '{spec.id}' requires 'model'")
                    if spec.api_key_env and "KEY" in spec.api_key_env:
                        pass
                default = data.get("default_model")
                if default and default != "auto" and default not in {s.id for s in registry.specs()}:
                    result["errors"].append(f"default_model '{default}' is not defined in models")
            elif "rank" in data and ("alpha" in data or "adapter_name" in data):
                result["kind"] = "finetuning"
                from ..finetuning.config import LoRAConfig

                cfg = LoRAConfig.from_dict(data)
                if cfg.method == "qlora" and not cfg.load_in_4bit:
                    result["errors"].append("qlora requires load_in_4bit")
            elif "model_name" in data and "num_layers" in data:
                result["kind"] = "model"
                cfg = ModelConfig.from_dict(data)
                unknown = self._unknown_keys(data, ModelConfig)
                if unknown:
                    result["warnings"].append(f"ignored unknown keys: {', '.join(unknown)}")
                _ = cfg.calculate_parameter_count()
            elif "sources" in data and isinstance(data["sources"], list):
                result["kind"] = "dataset"
                mix = DatasetMixConfig.from_yaml(p)
                allowed_top = set(DatasetMixConfig.__dataclass_fields__)
                unknown = sorted(set(data) - allowed_top)
                if unknown:
                    result["warnings"].append(f"ignored unknown keys: {', '.join(unknown)}")
                if min(mix.train_ratio, mix.val_ratio, mix.test_ratio) < 0:
                    result["errors"].append("dataset ratios cannot be negative")
                if abs(mix.train_ratio + mix.val_ratio + mix.test_ratio - 1.0) > 1e-6:
                    result["warnings"].append("dataset ratios do not sum to 1.0")
                if mix.max_sequence_length <= 0:
                    result["errors"].append("max_sequence_length must be > 0")
                for i, raw_source in enumerate(data["sources"]):
                    unknown_src = sorted(set(raw_source) - set(DatasetSourceConfig.__dataclass_fields__))
                    if unknown_src:
                        result["warnings"].append(f"sources[{i}] ignored unknown keys: {', '.join(unknown_src)}")
                    if not raw_source.get("name"):
                        result["errors"].append(f"sources[{i}] requires a name")
                    if raw_source.get("source_type", "local") == "local" and not Path(raw_source.get("path_or_identifier", "")).exists():
                        result["warnings"].append(f"sources[{i}] local path not present: {raw_source.get('path_or_identifier')}")
            elif "run_name" in data or "model_config_path" in data or "max_steps" in data:
                result["kind"] = "training"
                cfg = TrainingConfig.from_dict(data)
                unknown = self._unknown_keys(data, TrainingConfig)
                if unknown:
                    result["errors"].append(f"unknown training config keys: {', '.join(unknown)}")
                if cfg.batch_size <= 0 or cfg.gradient_accumulation_steps <= 0:
                    result["errors"].append("batch_size and gradient_accumulation_steps must be > 0")
                if cfg.max_steps < 0:
                    result["errors"].append("max_steps must be >= 0")
                if cfg.precision not in {"float32", "float16", "bfloat16"}:
                    result["errors"].append("precision must be float32, float16, or bfloat16")
                if not (0.0 < cfg.ema_decay < 1.0):
                    result["errors"].append("ema_decay must satisfy 0 < ema_decay < 1")
                if cfg.gradient_noise_interval < 1:
                    result["errors"].append("gradient_noise_interval must be >= 1")
                if cfg.gradient_noise_probe_elements < 1:
                    result["errors"].append("gradient_noise_probe_elements must be >= 1")
                if not Path(cfg.model_config_path).exists():
                    result["warnings"].append(f"model_config_path not found: {cfg.model_config_path}")
                if not Path(cfg.dataset_dir).exists():
                    result["warnings"].append(f"dataset_dir not found yet: {cfg.dataset_dir}")
            else:
                result["kind"] = "generic"
                result["warnings"].append("file did not match a known VEYRA config schema")
        except Exception as exc:
            result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["valid"] = not result["errors"]
        return result

    def validate_paths(self, paths: list[str | Path] | None = None) -> dict[str, Any]:
        if not paths:
            discovered: list[Path] = []
            for base in (Path("configs"),):
                if base.exists():
                    discovered.extend(sorted(base.rglob("*.yaml")))
                    discovered.extend(sorted(base.rglob("*.yml")))
            paths = discovered
        results = [self.validate_file(path) for path in paths]
        return {
            "valid": all(item["valid"] for item in results) and bool(results),
            "checked": len(results),
            "failed": sum(1 for item in results if not item["valid"]),
            "files": results,
        }
