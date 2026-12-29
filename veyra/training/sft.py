from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import time
from typing import Any
import torch
from torch.utils.data import DataLoader

from ..checkpoints.manager import CheckpointManager
from ..data.instruction import InstructionDataset
from ..model.model import VeyraLM


class SFTTrainer:
    """Supervised fine-tuning trainer for the in-repo VEYRA Transformer.

    This is the custom VEYRA-LM/Veyra-Instruct SFT track. It is separate from
    the Unsloth/PEFT/TRL QLoRA track used for pretrained base models.
    """

    def __init__(
        self,
        model: VeyraLM,
        train_dataset: InstructionDataset,
        val_dataset: InstructionDataset | None = None,
        output_dir: str | Path = "checkpoints/veyra_instruct_125m",
        learning_rate: float = 3e-5,
        min_learning_rate: float = 3e-6,
        max_steps: int = 1500,
        batch_size: int = 8,
        gradient_accumulation_steps: int = 4,
        warmup_steps: int = 100,
        device: str = "auto",
        eval_interval: int = 100,
        save_interval: int = 200,
        log_interval: int = 10,
        precision: str = "float32",
        resume_from: str | Path | None = None,
        seed: int = 42,
        max_time_seconds: float | None = None,
    ) -> None:
        if len(train_dataset) == 0:
            raise ValueError("SFT train dataset is empty after prompt-mask validation/filtering")
        torch.manual_seed(seed)
        self.model = model
        self.model.config.is_instruct = True
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.learning_rate = learning_rate
        self.min_learning_rate = min_learning_rate
        self.max_steps = max_steps
        self.effective_batch_size = max(1, min(batch_size, len(train_dataset)))
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.warmup_steps = warmup_steps
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.log_interval = log_interval
        self.max_time_seconds = max_time_seconds
        self.precision = precision.lower()
        if self.precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"Unsupported precision: {precision}")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("SFT config requests CUDA, but torch.cuda.is_available() is False")
        self.device = torch.device(device)
        if self.precision == "float16" and self.device.type != "cuda":
            raise ValueError("float16 mixed precision requires CUDA; use float32 or bfloat16 on CPU")
        # Keep master weights in float32 even when loading an fp16/bf16 exported model.pt
        # so AMP GradScaler.unscale_() never fails with "Attempting to unscale FP16 gradients".
        self.model.to(device=self.device, dtype=torch.float32)

        self.checkpoint_mgr = CheckpointManager(self.output_dir)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
        )
        self.scaler: Any = None
        self.amp_dtype: torch.dtype | None = None
        if self.precision == "float16":
            self.amp_dtype = torch.float16
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)
        elif self.precision == "bfloat16":
            self.amp_dtype = torch.bfloat16

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.effective_batch_size,
            shuffle=True,
            drop_last=False,
        )
        self.current_step = 0
        self.best_val_loss = float("inf")
        self._metrics_path = self.output_dir / "metrics.jsonl"
        self._write_manifest()
        if resume_from:
            self.resume_from_checkpoint(resume_from)

    def _autocast(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _write_manifest(self) -> None:
        with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "run_name": "veyra-instruct-sft",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "model_config": self.model.config.to_dict(),
                    "device": str(self.device),
                    "precision": self.precision,
                    "learning_rate": self.learning_rate,
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "validation_loss": None,
                },
                f,
                indent=2,
            )

    def _log_metrics(self, record: dict[str, Any]) -> None:
        with open(self._metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), **record}, ensure_ascii=False) + "\n")

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> None:
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"SFT checkpoint not found: {p}")
        payload = CheckpointManager._load_payload(p, map_location=self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        if payload.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.current_step = int(payload.get("step", 0))
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        if "rng_state" in payload:
            rng_state = payload["rng_state"]
            if not isinstance(rng_state, torch.ByteTensor):
                rng_state = torch.as_tensor(rng_state, dtype=torch.uint8)
            torch.set_rng_state(rng_state.cpu())
        self._log_metrics({"event": "resumed", "step": self.current_step, "checkpoint": str(p)})

    @staticmethod
    def _valid_token_count(input_ids: torch.Tensor, labels: torch.Tensor) -> int:
        valid = int((labels != -100).sum().item())
        return valid if valid > 0 else int(input_ids.numel())

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.learning_rate * (step + 1) / max(1, self.warmup_steps)
        if step >= self.max_steps:
            return self.min_learning_rate
        ratio = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
        return self.min_learning_rate + coeff * (self.learning_rate - self.min_learning_rate)

    @torch.no_grad()
    def evaluate(self, max_batches: int = 50) -> dict[str, float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return {}
        was_training = self.model.training
        self.model.eval()
        loader = DataLoader(self.val_dataset, batch_size=self.effective_batch_size, shuffle=False)
        total_loss = 0.0
        total_tokens = 0
        batches = 0
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            with self._autocast():
                output = self.model(input_ids, labels=labels)
            if output.loss is None:
                continue
            tokens = self._valid_token_count(input_ids, labels)
            total_loss += float(output.loss.item()) * tokens
            total_tokens += tokens
            batches += 1
            if batches >= max_batches:
                break
        self.model.train(was_training)
        if total_tokens == 0:
            return {}
        avg_loss = total_loss / total_tokens
        return {"val_loss": avg_loss, "val_perplexity": math.exp(min(avg_loss, 50.0)), "val_tokens": total_tokens}

    def train(self) -> dict[str, Any]:
        if self.current_step >= self.max_steps:
            raise ValueError(f"Resume step {self.current_step} is already >= max_steps {self.max_steps}")
        self.model.train()
        print("\n" + "=" * 70)
        print("  SUPERVISED FINE-TUNING (SFT) INITIALIZED: VEYRA-INSTRUCT")
        print("=" * 70)
        print(f"  Base Architecture : {self.model.config.model_name}")
        print(f"  Instruction Pairs : {len(self.train_dataset):,}")
        print(f"  Validation Pairs  : {len(self.val_dataset) if self.val_dataset else 0:,}")
        print(f"  Target Steps      : {self.max_steps:,}")
        print(f"  Learning Rate     : {self.learning_rate}")
        print(f"  Device            : {self.device} ({self.precision})")
        print("=" * 70 + "\n")

        train_iter = iter(self.train_loader)
        accum_loss = 0.0
        logged_steps = 0
        step_loss = 0.0
        start_time = time.time()
        step_start_time = time.time()

        while self.current_step < self.max_steps:
            if self.max_time_seconds and (time.time() - start_time) >= self.max_time_seconds:
                print(
                    f"\n[SFT SESSION GUARD] Elapsed time reached {self.max_time_seconds:.0f}s. "
                    "Saving checkpoint and exiting gracefully."
                )
                break

            try:
                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                usable_microsteps = 0

                for _ in range(self.gradient_accumulation_steps):
                    try:
                        batch = next(train_iter)
                    except StopIteration:
                        train_iter = iter(self.train_loader)
                        batch = next(train_iter)
                    input_ids = batch["input_ids"].to(self.device)
                    labels = batch["labels"].to(self.device)
                    with self._autocast():
                        output = self.model(input_ids, labels=labels)
                        loss = output.loss
                    if loss is None:
                        continue
                    if torch.isnan(loss) or torch.isinf(loss):
                        raise FloatingPointError(f"NaN/Inf SFT loss at step {self.current_step}")
                    scaled = loss / self.gradient_accumulation_steps
                    if self.scaler is not None:
                        self.scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    log_loss = output.main_loss if getattr(output, "main_loss", None) is not None else loss
                    step_loss += float(log_loss.detach().item()) / self.gradient_accumulation_steps
                    usable_microsteps += 1

                if usable_microsteps == 0:
                    continue

                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0).item())
                lr = self.get_lr(self.current_step)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.current_step += 1
                accum_loss += step_loss
                logged_steps += 1
            except KeyboardInterrupt:
                print("\n[SFT INTERRUPTED] Saving latest checkpoint and exporting model before exit...")
                break

            if self.current_step % max(1, self.log_interval) == 0:
                avg_loss = accum_loss / max(1, logged_steps)
                ppl = math.exp(min(avg_loss, 50.0))
                elapsed = max(1e-5, time.time() - step_start_time)
                print(
                    f"[SFT] Step {self.current_step:04d}/{self.max_steps:04d} | "
                    f"Loss: {avg_loss:.4f} | PPL: {ppl:.2f} | LR: {lr:.2e} | Grad: {grad_norm:.2f}"
                )
                self._log_metrics({
                    "event": "train",
                    "step": self.current_step,
                    "train_loss": avg_loss,
                    "train_perplexity": ppl,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "seconds_since_log": elapsed,
                })
                accum_loss = 0.0
                logged_steps = 0
                step_start_time = time.time()

            if self.eval_interval > 0 and self.current_step % self.eval_interval == 0:
                metrics = self.evaluate()
                if metrics:
                    self._log_metrics({"event": "eval", "step": self.current_step, **metrics})
                    print(f"--> [SFT EVAL] Step {self.current_step} | Val Loss: {metrics['val_loss']:.4f}")
                    if metrics["val_loss"] < self.best_val_loss:
                        self.best_val_loss = metrics["val_loss"]
                        best_dtype = self.precision if self.precision in {"float16", "bfloat16"} else None
                        self.checkpoint_mgr.save_checkpoint(
                            self.model,
                            None,
                            self.current_step,
                            metrics["val_loss"],
                            self.model.config,
                            tag="best.pt",
                            include_rng_state=False,
                            weights_dtype=best_dtype,
                            extra={
                                "best_val_loss": self.best_val_loss,
                                "val_loss": metrics["val_loss"],
                                "weights_only_best": True,
                            },
                        )

            if self.save_interval > 0 and self.current_step % self.save_interval == 0:
                self.checkpoint_mgr.save_checkpoint(
                    self.model,
                    self.optimizer,
                    self.current_step,
                    step_loss,
                    self.model.config,
                    tag="latest.pt",
                    extra={"best_val_loss": self.best_val_loss},
                )

        final_path = self.checkpoint_mgr.save_checkpoint(
            self.model,
            self.optimizer,
            self.current_step,
            step_loss,
            self.model.config,
            tag="latest.pt",
            extra={"best_val_loss": self.best_val_loss},
        )
        export_precision = self.precision if self.precision in {"float16", "bfloat16"} else "float32"
        inference_path = self.checkpoint_mgr.export_inference_model(
            self.model,
            self.model.config,
            self.output_dir / "model.pt",
            precision=export_precision,
        )
        validation_loss = self.best_val_loss if math.isfinite(self.best_val_loss) else None
        self._log_metrics({
            "event": "complete",
            "step": self.current_step,
            "final_loss": step_loss,
            "validation_loss": validation_loss,
            "elapsed_seconds": time.time() - start_time,
        })
        print("\n" + "=" * 70)
        print(f"  SFT COMPLETE: VEYRA-INSTRUCT SAVED TO {final_path}")
        print("=" * 70 + "\n")
        return {
            "final_step": self.current_step,
            "checkpoint": str(final_path),
            "inference_model": str(inference_path),
            "best_val_loss": validation_loss,
            "validation_loss": validation_loss,
            "metrics_file": str(self._metrics_path),
        }
