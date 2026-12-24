from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LoRAConfig:
    """YAML-driven configuration for VEYRA-Adapter LoRA/QLoRA training."""

    adapter_name: str = "veyra-adapter-0.5b"
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir: str = "adapters/veyra-adapter-0.5b"
    method: str = "qlora"  # qlora | lora
    dataset_path: str = "data/processed/sft/train.jsonl"
    eval_dataset_path: str | None = "data/processed/sft/val.jsonl"
    dataset_manifest: str | None = "data/processed/sft/manifest.json"
    max_seq_length: int = 1024
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ])
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    max_steps: int = 60
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 5
    logging_steps: int = 1
    save_steps: int = 30
    eval_steps: int | None = None
    max_grad_norm: float = 0.3
    optim: str = "paged_adamw_8bit"
    lr_scheduler_type: str = "cosine"
    seed: int = 42
    packing: bool = False
    report_to: str = "none"
    gradient_checkpointing: bool = True
    base_model_revision: str | None = None
    dataset_revision: str | None = None

    def __post_init__(self) -> None:
        if self.method not in {"lora", "qlora"}:
            raise ValueError("method must be 'lora' or 'qlora'")
        if self.rank <= 0:
            raise ValueError("rank must be > 0")
        if self.alpha <= 0:
            raise ValueError("alpha must be > 0")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not self.target_modules:
            raise ValueError("target_modules must not be empty")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be > 0")
        if self.max_seq_length <= 0:
            raise ValueError("max_seq_length must be > 0")
        if self.method == "qlora" and not self.load_in_4bit:
            raise ValueError("method=qlora requires load_in_4bit: true")
        if self.bnb_4bit_quant_type not in {"nf2", "nf4", "fp4"}:
            raise ValueError("bnb_4bit_quant_type must be nf2, nf4, or fp4")
        if self.bnb_4bit_compute_dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("bnb_4bit_compute_dtype must be float16, bfloat16, or float32")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.eval_dataset_path and self.eval_dataset_path.replace("\\", "/").endswith("/test.jsonl"):
            raise ValueError("eval_dataset_path must not be the held-out test split")
        if self.dataset_path.replace("\\", "/").endswith("/test.jsonl"):
            raise ValueError("dataset_path must not be the held-out test split")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoRAConfig":
        valid = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - valid)
        if unknown:
            raise ValueError(f"Unknown LoRA config keys: {', '.join(unknown)}")
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoRAConfig":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"LoRA config not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError("LoRA YAML config must be a mapping")
        return cls.from_dict(data)
