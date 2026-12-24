from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
from typing import Any

from ..data.dataset_pipeline import DatasetAuditor, DatasetLoader, DatasetValidator
from .adapters import AdapterManager, AdapterMetadata
from .config import LoRAConfig


class TrainingDependenciesMissing(RuntimeError):
    pass


class HardwareRequirementError(RuntimeError):
    pass


@dataclass
class EnvironmentReport:
    cuda_available: bool
    device: str | None
    vram_gb: float | None
    dependencies: dict[str, bool]
    missing_dependencies: list[str]
    disk_free_gb: float
    platform: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class TrainingManager:
    """Single training integration layer for VEYRA-LM SFT preparation and VEYRA-Adapter.

    LoRA/QLoRA training uses one path: Unsloth FastLanguageModel (built on
    Transformers + PEFT + bitsandbytes) with TRL SFTTrainer.
    """

    def __init__(self, adapters_root: str | Path = "adapters") -> None:
        self.adapters = AdapterManager(adapters_root)

    @staticmethod
    def environment_report() -> EnvironmentReport:
        dependencies = {
            name: importlib.util.find_spec(name) is not None
            for name in (
                "torch", "transformers", "datasets", "peft", "trl", "bitsandbytes", "unsloth", "accelerate",
            )
        }
        cuda_available = False
        device = None
        vram_gb = None
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                device = torch.cuda.get_device_name(0)
                vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        except Exception:
            pass
        free_gb = round(shutil.disk_usage(".").free / (1024 ** 3), 2)
        missing = [name for name, ok in dependencies.items() if not ok]
        return EnvironmentReport(
            cuda_available=cuda_available,
            device=device,
            vram_gb=vram_gb,
            dependencies=dependencies,
            missing_dependencies=missing,
            disk_free_gb=free_gb,
            platform=platform.platform(),
        )

    @staticmethod
    def prepare_dataset(
        source: str | Path,
        output_dir: str | Path,
        file_format: str | None = None,
        tokenizer: Any = None,
        context_length: int | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        max_samples: int | None = None,
        near_duplicate: bool = False,
        seed: int = 42,
    ) -> dict[str, Any]:
        auditor = DatasetAuditor(seed=seed)
        return auditor.run(
            source=source,
            output_dir=output_dir,
            file_format=file_format,
            tokenizer=tokenizer,
            context_length=context_length,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            max_samples=max_samples,
            near_duplicate=near_duplicate,
        )

    @staticmethod
    def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
        file = Path(path)
        if not file.exists():
            raise FileNotFoundError(f"Dataset file not found: {file}")
        records: list[dict[str, Any]] = []
        with open(file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL in {file} line {line_no}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Expected JSON object in {file} line {line_no}")
                records.append(record)
        return records

    @staticmethod
    def _records_to_texts(records: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, str]]:
        formatted: list[dict[str, str]] = []
        for record in records:
            if "messages" in record:
                messages = record["messages"]
                if not hasattr(tokenizer, "apply_chat_template"):
                    raise RuntimeError("Tokenizer does not expose apply_chat_template; cannot format chat data")
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                formatted.append({"text": text})
            elif "text" in record:
                formatted.append({"text": str(record["text"])})
            elif "prompt" in record and "response" in record:
                messages = [
                    {"role": "user", "content": str(record["prompt"])},
                    {"role": "assistant", "content": str(record["response"])},
                ]
                if not hasattr(tokenizer, "apply_chat_template"):
                    formatted.append({"text": f"User: {record['prompt']}\nAssistant: {record['response']}"})
                else:
                    formatted.append({"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)})
            else:
                raise ValueError("SFT records must contain messages, text, or prompt+response")
        return formatted

    @staticmethod
    def _validate_dataset(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if path.name.lower().startswith("test"):
            raise ValueError("Refusing to train on a test-split file; test data must never be used for training")
        records = TrainingManager._load_jsonl(path)
        validator = DatasetValidator()
        report = validator.validate(records)
        if report["invalid"] > 0:
            sample = report["issues"][:3]
            raise ValueError(f"Dataset validation failed for {path}: {report['invalid']} invalid records; {sample}")
        return records, report

    def check_requirements(self, config: LoRAConfig, require_gpu: bool = True) -> EnvironmentReport:
        env = TrainingManager.environment_report()
        required = ["torch", "transformers", "datasets", "peft", "trl", "bitsandbytes", "unsloth"]
        missing = [name for name in required if not env.dependencies.get(name)]
        if missing:
            raise TrainingDependenciesMissing(
                "LoRA/QLoRA training requires the Unsloth stack. Missing packages: "
                + ", ".join(missing)
                + ". On a Linux GPU environment install: pip install unsloth trl peft transformers bitsandbytes datasets accelerate"
            )
        if require_gpu and not env.cuda_available:
            raise HardwareRequirementError(
                "QLoRA/LoRA training on a 0.5B-1.5B model requires a CUDA GPU. "
                "Use Kaggle/Colab GPU runtime or a CUDA machine; this machine has no CUDA device."
            )
        if config.load_in_4bit and importlib.util.find_spec("bitsandbytes") is None:
            raise TrainingDependenciesMissing("4-bit QLoRA requires bitsandbytes")
        return env

    def plan(self, config: LoRAConfig) -> dict[str, Any]:
        env = TrainingManager.environment_report()
        required = ["torch", "transformers", "datasets", "peft", "trl", "bitsandbytes", "unsloth"]
        missing = [name for name in required if not env.dependencies.get(name)]
        dataset_path = Path(config.dataset_path)
        eval_path = Path(config.eval_dataset_path) if config.eval_dataset_path else None
        return {
            "adapter_name": config.adapter_name,
            "method": config.method,
            "base_model": config.base_model,
            "rank": config.rank,
            "alpha": config.alpha,
            "target_modules": config.target_modules,
            "load_in_4bit": config.load_in_4bit,
            "dataset_path": str(dataset_path),
            "dataset_exists": dataset_path.exists(),
            "eval_dataset_path": str(eval_path) if eval_path else None,
            "eval_dataset_exists": bool(eval_path and eval_path.exists()),
            "output_dir": config.output_dir,
            "environment": env.to_dict(),
            "required_packages_missing": missing,
            "gpu_ready": env.cuda_available,
            "can_train_here": not missing and env.cuda_available,
            "note": (
                "Dry run only; no model was downloaded and no training was started."
                if (missing or not env.cuda_available)
                else "Environment dependencies and CUDA are present; run without --dry-run to train."
            ),
        }

    @staticmethod
    def train_custom_sft_from_records(
        train_records: list[dict[str, Any]],
        val_records: list[dict[str, Any]],
        base_checkpoint: str | Path,
        tokenizer_path: str | Path,
        output_dir: str | Path,
        max_steps: int = 100,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Explicitly opt-in SFT of the custom VEYRA-LM checkpoint (never random init)."""
        from ..checkpoints.manager import CheckpointManager
        from ..config.model_config import ModelConfig
        from ..data.instruction import InstructionDataset
        from ..tokenizer.bpe import VeyraTokenizer
        from ..training.sft import SFTTrainer

        checkpoint = Path(base_checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Base checkpoint not found: {checkpoint}. Refusing to fine-tune a randomly initialized model."
            )
        cfg_file = checkpoint.parent / "model_config.yaml"
        if cfg_file.exists():
            config = ModelConfig.from_yaml(cfg_file)
        else:
            model_payload = CheckpointManager._load_payload(checkpoint, map_location="cpu")
            config = ModelConfig.from_dict(model_payload["model_config"])
        tokenizer = VeyraTokenizer.load(tokenizer_path)
        model, _ = CheckpointManager.load_checkpoint(checkpoint, device="cpu")
        train_ds = InstructionDataset(train_records, tokenizer, max_length=config.context_length)
        val_ds = InstructionDataset(val_records, tokenizer, max_length=config.context_length) if val_records else None
        trainer = SFTTrainer(
            model=model,
            train_dataset=train_ds,
            val_dataset=val_ds,
            output_dir=output_dir,
            max_steps=max_steps,
            **kwargs,
        )
        return trainer.train()

    def train(self, config: LoRAConfig, dry_run: bool = False) -> dict[str, Any]:
        """Trains VEYRA-Adapter via the single Unsloth + PEFT + TRL QLoRA path."""
        if dry_run:
            return self.plan(config)
        env = self.check_requirements(config)
        dataset_path = Path(config.dataset_path)
        if dataset_path.is_dir():
            dataset_path = dataset_path / "train.jsonl"
        train_records, train_validation = self._validate_dataset(dataset_path)
        val_records: list[dict[str, Any]] = []
        if config.eval_dataset_path:
            eval_path = Path(config.eval_dataset_path)
            if eval_path.exists():
                val_records, _ = self._validate_dataset(eval_path)
        if not train_records:
            raise ValueError(f"Training dataset is empty: {dataset_path}")

        # Import order follows Unsloth guidance: import unsloth before TRL/Transformers training setup.
        import inspect
        from unsloth import FastLanguageModel  # type: ignore
        from datasets import Dataset  # type: ignore
        from trl import SFTConfig, SFTTrainer  # type: ignore
        from transformers import TrainingArguments  # type: ignore

        import torch
        import trl
        import transformers
        import peft
        import bitsandbytes

        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        compute_dtype = getattr(torch, config.bnb_4bit_compute_dtype)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config.base_model,
            max_seq_length=config.max_seq_length,
            dtype=None,
            load_in_4bit=config.load_in_4bit,
            token=os.environ.get("HF_TOKEN") or None,
        )
        if config.method == "qlora" and not config.load_in_4bit:
            raise ValueError("QLoRA requires load_in_4bit")
        model = FastLanguageModel.get_peft_model(
            model,
            r=config.rank,
            target_modules=config.target_modules,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
            bias="none",
            use_gradient_checkpointing="unsloth" if config.gradient_checkpointing else False,
            random_state=config.seed,
            use_rslora=False,
            loftq_config=None,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        formatted_train = TrainingManager._records_to_texts(train_records, tokenizer)
        train_dataset = Dataset.from_list(formatted_train)
        eval_dataset = Dataset.from_list(TrainingManager._records_to_texts(val_records, tokenizer)) if val_records else None

        bf16_supported = bool(env.cuda_available and torch.cuda.is_bf16_supported())
        use_bf16 = config.bnb_4bit_compute_dtype == "bfloat16" and bf16_supported
        use_fp16 = env.cuda_available and (
            config.bnb_4bit_compute_dtype == "float16"
            or (config.bnb_4bit_compute_dtype == "bfloat16" and not bf16_supported)
        )
        if config.bnb_4bit_compute_dtype == "bfloat16" and env.cuda_available and not bf16_supported:
            print("[WARN] GPU does not support bfloat16 (e.g. T4/P100); using fp16 instead.")

        config_kwargs: dict[str, Any] = {
            "output_dir": str(output_dir),
            "max_steps": config.max_steps,
            "per_device_train_batch_size": config.per_device_train_batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "learning_rate": config.learning_rate,
            "warmup_steps": config.warmup_steps,
            "logging_steps": config.logging_steps,
            "save_steps": config.save_steps,
            "eval_steps": config.eval_steps,
            "save_strategy": "steps",
            "eval_strategy": "steps" if eval_dataset is not None and config.eval_steps else "no",
            "seed": config.seed,
            "max_grad_norm": config.max_grad_norm,
            "optim": config.optim,
            "lr_scheduler_type": config.lr_scheduler_type,
            "report_to": config.report_to,
            "fp16": use_fp16,
            "bf16": use_bf16,
            "dataset_text_field": "text",
            "packing": config.packing,
            "gradient_checkpointing": config.gradient_checkpointing,
            "remove_unused_columns": False,
        }
        # TRL renamed max_seq_length to max_length in some releases.
        if "max_length" in getattr(SFTConfig, "__dataclass_fields__", {}):
            config_kwargs["max_length"] = config.max_seq_length
        else:
            config_kwargs["max_seq_length"] = config.max_seq_length
        # Filter kwargs for compatibility with older/newer SFTConfig/Transformers.
        sft_fields = set(getattr(SFTConfig, "__dataclass_fields__", {}))
        if sft_fields:
            filtered = {}
            for key, value in config_kwargs.items():
                if key in sft_fields:
                    filtered[key] = value
            config_kwargs = filtered
        args = SFTConfig(**config_kwargs)

        trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "args": args,
        }
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer
        trainer = SFTTrainer(**trainer_kwargs)
        train_result = trainer.train()
        trainer.save_model(str(output_dir))
        if hasattr(trainer, "save_state"):
            try:
                trainer.save_state()
            except Exception:
                pass
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(output_dir))

        training_loss = getattr(train_result, "training_loss", None)
        val_loss = None
        log_history = getattr(getattr(trainer, "state", None), "log_history", []) or []
        for entry in reversed(log_history):
            if "eval_loss" in entry and entry["eval_loss"] is not None:
                val_loss = float(entry["eval_loss"])
                break
            if "validation_loss" in entry and entry["validation_loss"] is not None:
                val_loss = float(entry["validation_loss"])
                break

        metadata = AdapterMetadata(
            id=config.adapter_name,
            name=config.adapter_name,
            base_model=config.base_model,
            method=config.method,
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
            target_modules=config.target_modules,
            quantized_base=config.load_in_4bit,
            base_model_revision=config.base_model_revision,
            dataset_manifest=config.dataset_manifest,
            train_examples=len(train_records),
            train_steps=config.max_steps,
            trainable_parameters=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            validation_loss=val_loss,
            train_loss=float(training_loss) if training_loss is not None else None,
            package_versions={
                "transformers": transformers.__version__,
                "trl": trl.__version__,
                "peft": peft.__version__,
                "bitsandbytes": getattr(bitsandbytes, "__version__", "unknown"),
                "torch": torch.__version__,
                "unsloth": "installed",
            },
            status="trained",
        )
        self.adapters.write_metadata(output_dir, metadata)
        # Save the audit/validation summary next to the adapter without copying data.
        with open(output_dir / "training_manifest.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "config": config.to_dict(),
                    "environment": env.to_dict(),
                    "dataset_validation": train_validation,
                    "train_records": len(train_records),
                    "val_records": len(val_records),
                    "validation_loss": val_loss,
                    "train_loss": metadata.train_loss,
                    "log_history": log_history,
                },
                f,
                indent=2,
            )
        return {
            "status": "trained",
            "adapter_dir": str(output_dir),
            "metadata": metadata.to_dict(),
            "train_examples": len(train_records),
            "validation_loss": val_loss,
            "train_loss": metadata.train_loss,
        }
