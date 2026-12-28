from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import time
from typing import Any, Iterator
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..checkpoints.manager import CheckpointManager
from ..config.model_config import ModelConfig
from ..config.training_config import TrainingConfig
from ..data.pipeline import ShardedTokenDataset
from ..model.model import VeyraLM


class Trainer:
    """Training engine for VEYRA-LM with AMP, resume, metrics, and safeguards."""

    def __init__(
        self,
        model: VeyraLM,
        training_config: TrainingConfig,
        train_dataset: ShardedTokenDataset,
        val_dataset: ShardedTokenDataset | None = None,
    ) -> None:
        self.raw_model = model
        self.config = training_config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        # Detect optional torchrun DDP multi-GPU execution cleanly.
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.is_ddp = self.world_size > 1 and dist.is_available() and dist.is_initialized()
        if not self.is_ddp:
            self.world_size = 1
            self.rank = 0
            self.local_rank = 0
        self.is_main = self.rank == 0

        if self.is_ddp:
            self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
            if self.device.type == "cuda":
                torch.cuda.set_device(self.local_rank)
        elif self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Training config requests CUDA, but torch.cuda.is_available() is False")
        self.precision = self.config.precision.lower()
        if self.precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"Unsupported precision: {self.config.precision}")
        if self.precision == "float16" and self.device.type != "cuda":
            raise ValueError("float16 mixed precision requires CUDA; use float32 or bfloat16 on CPU")

        self.raw_model.to(self.device)
        if self.is_ddp and self.device.type == "cuda":
            self.model: torch.nn.Module = DDP(self.raw_model, device_ids=[self.local_rank])
        elif self.is_ddp:
            self.model = DDP(self.raw_model)
        else:
            self.model = self.raw_model

        self.checkpoint_mgr = CheckpointManager(self.config.output_dir)
        self.optimizer = self._create_optimizer()
        self._build_amp()

        if len(self.train_dataset) == 0:
            raise ValueError(
                "Training dataset contains 0 sequences! "
                "Ensure sufficient raw text is placed under data/raw/ and sharded before training."
            )

        effective_batch_size = min(self.config.batch_size, max(1, len(self.train_dataset) // self.world_size))
        if effective_batch_size < self.config.batch_size and self.is_main:
            print(
                f"[WARN] Train dataset only has {len(self.train_dataset)} sequences across {self.world_size} rank(s). "
                f"Adjusting batch_size from {self.config.batch_size} to {effective_batch_size}."
            )
        self.effective_batch_size = effective_batch_size
        self.train_sampler: DistributedSampler | None = (
            DistributedSampler(
                self.train_dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                seed=self.config.seed,
                drop_last=True,
            )
            if self.is_ddp
            else None
        )
        num_workers = int(getattr(self.config, "num_workers", 0)) if (self.device.type == "cuda" and os.name != "nt") else 0
        pin_mem = bool(getattr(self.config, "pin_memory", True)) and self.device.type == "cuda"
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=effective_batch_size,
            shuffle=(self.train_sampler is None),
            sampler=self.train_sampler,
            drop_last=False if len(self.train_dataset) < (effective_batch_size * self.world_size) else True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            persistent_workers=(num_workers > 0),
        )
        self._epoch = 0

        self.current_step = 0
        self.best_val_loss = float("inf")
        torch.manual_seed(self.config.seed + self.rank)
        self._metrics_path = self.checkpoint_mgr.checkpoint_dir / self.config.metrics_file
        if self.is_main:
            self._write_manifest()

    # ------------------------------------------------------------- AMP / setup
    def _build_amp(self) -> None:
        self.scaler: Any = None
        self.amp_dtype: torch.dtype | None = None
        if self.precision == "float16":
            self.amp_dtype = torch.float16
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)
        elif self.precision == "bfloat16":
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = None

    def _autocast(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def _log_metrics(self, record: dict[str, Any]) -> None:
        entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        with open(self._metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _write_manifest(self) -> None:
        manifest = {
            "run_name": self.config.run_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_config": self.raw_model.config.to_dict(),
            "training_config": self.config.to_dict(),
            "resolved_device": str(self.device),
            "world_size": self.world_size,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "validation_loss": None,
        }
        path = self.checkpoint_mgr.checkpoint_dir / "manifest.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Restores model, optimizer, step, scheduler position (step), RNG, and best validation loss."""
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found for resume: {p}")
        payload = CheckpointManager._load_payload(p, map_location=self.device)
        self.raw_model.load_state_dict(payload["model_state_dict"])
        if payload.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.current_step = int(payload.get("step", 0))
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        if "rng_state" in payload:
            rng_state = payload["rng_state"]
            if not isinstance(rng_state, torch.ByteTensor):
                rng_state = torch.as_tensor(rng_state, dtype=torch.uint8)
            torch.set_rng_state(rng_state.cpu())
        if "cuda_rng_state" in payload and torch.cuda.is_available():
            try:
                states = payload["cuda_rng_state"]
                if len(states) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all([s.cpu() for s in states])
            except Exception:
                pass
        if self.is_main:
            self._log_metrics({
                "event": "resumed",
                "checkpoint": str(p),
                "step": self.current_step,
                "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
            })
            print(f"--> Resumed training from step {self.current_step} ({p})")

    def _create_optimizer(self) -> torch.optim.AdamW:
        decay_params = []
        nodecay_params = []
        for _name, param in self.raw_model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                nodecay_params.append(param)
        groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        use_fused = bool(getattr(self.config, "use_fused_adamw", True)) and self.device.type == "cuda"
        extra_kwargs: dict[str, Any] = {}
        if use_fused:
            try:
                return torch.optim.AdamW(
                    groups,
                    lr=self.config.learning_rate,
                    betas=(self.config.adam_beta1, self.config.adam_beta2),
                    eps=self.config.adam_eps,
                    fused=True,
                )
            except Exception:
                pass
        return torch.optim.AdamW(
            groups,
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            eps=self.config.adam_eps,
            **extra_kwargs,
        )

    def get_lr(self, step: int) -> float:
        if step < self.config.warmup_steps:
            return self.config.learning_rate * (step + 1) / max(1, self.config.warmup_steps)
        if step >= self.config.max_steps:
            return self.config.min_learning_rate
        schedule = str(getattr(self.config, "lr_schedule", "cosine")).lower()
        if schedule == "wsd":
            # Warmup-Stable-Decay (modded-nanogpt / MiniCPM / SmolLM2)
            decay_ratio_cfg = min(0.5, max(0.05, float(getattr(self.config, "wsd_decay_ratio", 0.2))))
            decay_steps = max(1, int(self.config.max_steps * decay_ratio_cfg))
            decay_start = max(self.config.warmup_steps, self.config.max_steps - decay_steps)
            if step < decay_start:
                return self.config.learning_rate
            progress = (step - decay_start) / max(1, self.config.max_steps - decay_start)
            coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.config.min_learning_rate + coeff * (self.config.learning_rate - self.config.min_learning_rate)
        decay_ratio = (step - self.config.warmup_steps) / max(1, self.config.max_steps - self.config.warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.config.min_learning_rate + coeff * (self.config.learning_rate - self.config.min_learning_rate)

    def _effective_token_count(self, input_ids: torch.Tensor, labels: torch.Tensor | None) -> int:
        if labels is None:
            return int(input_ids.numel())
        valid = int((labels != -100).sum().item())
        return valid if valid > 0 else int(input_ids.numel())

    @torch.no_grad()
    def evaluate(self, max_batches: int | None = None) -> dict[str, float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return {}
        was_training = self.raw_model.training
        self.raw_model.eval()
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.effective_batch_size,
            shuffle=False,
        )
        total_loss = 0.0
        total_tokens = 0
        batches = 0
        limit = max_batches or self.config.eval_batches
        for batch in val_loader:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            with self._autocast():
                output = self.raw_model(input_ids, labels=labels, z_loss_coef=0.0)
            if output.loss is None:
                continue
            tokens = self._effective_token_count(input_ids, labels)
            total_loss += float(output.loss.item()) * tokens
            total_tokens += tokens
            batches += 1
            if batches >= limit:
                break
        self.raw_model.train(was_training)
        if total_tokens == 0:
            return {}
        avg_loss = total_loss / total_tokens
        return {
            "val_loss": avg_loss,
            "val_perplexity": math.exp(min(avg_loss, 50.0)),
            "val_tokens": total_tokens,
            "val_batches": batches,
        }

    def train(self) -> dict[str, Any]:
        if self.config.resume_from:
            self.resume_from_checkpoint(self.config.resume_from)
        if self.current_step >= self.config.max_steps:
            raise ValueError(
                f"Resume step {self.current_step} is already >= max_steps {self.config.max_steps}"
            )

        z_loss_coef = float(getattr(self.config, "z_loss_coef", 0.0))
        lr_schedule = str(getattr(self.config, "lr_schedule", "cosine")).lower()
        global_tokens_per_step = (
            self.effective_batch_size
            * self.config.gradient_accumulation_steps
            * self.world_size
            * int(self.raw_model.config.context_length)
        )

        self.model.train()
        if self.is_main:
            print("\n" + "=" * 70)
            print(f"  VEYRA-LM TRAINING INITIALIZED: {self.config.run_name}")
            print("=" * 70)
            print(f"  Model Architecture : {self.raw_model.config.model_name}")
            print(f"  Parameters         : {self.raw_model.get_num_params():,}")
            print(f"  Compute Device     : {self.device} (world_size={self.world_size})")
            print(f"  Precision          : {self.config.precision}")
            print(f"  QK-Norm / Z-Loss   : {bool(getattr(self.raw_model.config, 'qk_norm', False))} / {z_loss_coef}")
            print(f"  LR Schedule        : {lr_schedule} (peak={self.config.learning_rate:.2e}, min={self.config.min_learning_rate:.2e})")
            print(f"  Micro-Batch /Rank  : {self.effective_batch_size}")
            print(f"  Grad Accumulation  : {self.config.gradient_accumulation_steps}")
            print(f"  Global Tokens/Step : {global_tokens_per_step:,}")
            print(f"  Max Steps          : {self.config.max_steps}")
            print(f"  Dataset Sequences  : {len(self.train_dataset):,}")
            print("=" * 70 + "\n")

        train_iter: Iterator[dict[str, torch.Tensor]] = iter(self.train_loader)
        accum_loss = 0.0
        logged_steps = 0
        tokens_processed = 0
        start_time = time.time()
        step_start_time = time.time()
        step_loss = 0.0
        run_tokens = 0

        while self.current_step < self.config.max_steps:
            should_stop = int(
                bool(self.config.max_time_seconds and (time.time() - start_time) >= self.config.max_time_seconds)
            )
            if self.is_ddp:
                stop_tensor = torch.tensor([should_stop], dtype=torch.int32, device=self.device)
                dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
                should_stop = int(stop_tensor.item())
            if should_stop:
                if self.is_main:
                    print(
                        f"\n[SESSION GUARD] Elapsed time reached {self.config.max_time_seconds:.0f}s. "
                        "Saving checkpoint and exiting gracefully."
                    )
                break

            try:
                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0

                for _micro_step in range(self.config.gradient_accumulation_steps):
                    try:
                        batch = next(train_iter)
                    except StopIteration:
                        if self.train_sampler is not None:
                            self._epoch += 1
                            self.train_sampler.set_epoch(self._epoch)
                        train_iter = iter(self.train_loader)
                        batch = next(train_iter)

                    input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                    labels = batch["labels"].to(self.device, non_blocking=True)
                    sync_ctx = (
                        self.model.no_sync()
                        if (self.is_ddp and _micro_step < self.config.gradient_accumulation_steps - 1)
                        else nullcontext()
                    )
                    with sync_ctx:
                        with self._autocast():
                            output = self.model(input_ids, labels=labels, z_loss_coef=z_loss_coef)
                            loss = output.loss
                        if loss is None:
                            raise RuntimeError("Model did not return loss during training forward pass.")
                        if self.config.detect_nan and (torch.isnan(loss) or torch.isinf(loss)):
                            raise FloatingPointError(
                                f"CRITICAL: NaN/Inf detected at step {self.current_step}. Aborting to preserve state."
                            )
                        scaled_loss = loss / self.config.gradient_accumulation_steps
                        if self.scaler is not None:
                            self.scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()
                    step_loss += float(loss.item()) / self.config.gradient_accumulation_steps
                    batch_tokens = self._effective_token_count(input_ids, labels) * self.world_size
                    tokens_processed += batch_tokens
                    run_tokens += batch_tokens

                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.config.clip_grad_norm).item()
                )
                if self.is_main and self.config.max_grad_norm_warn > 0 and grad_norm > self.config.max_grad_norm_warn:
                    print(f"[WARN] Large grad norm at step {self.current_step}: {grad_norm:.2f}")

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
                if self.is_main:
                    print("\n[INTERRUPTED] Saving latest checkpoint and exporting model before exit...")
                break

            if self.is_main and self.current_step % max(1, self.config.log_interval) == 0:
                elapsed = max(1e-5, time.time() - step_start_time)
                tok_sec = tokens_processed / elapsed
                avg_train_loss = accum_loss / max(1, logged_steps)
                ppl = math.exp(min(avg_train_loss, 50.0))
                remaining_steps = self.config.max_steps - self.current_step
                eta_sec = remaining_steps * (elapsed / max(1, logged_steps))
                print(
                    f"Step {self.current_step:05d}/{self.config.max_steps:05d} | "
                    f"Train Loss: {avg_train_loss:.4f} | PPL: {ppl:.2f} | LR: {lr:.2e} | "
                    f"Grad: {grad_norm:.2f} | Tok/s: {tok_sec:,.0f} | ETA: {int(eta_sec)}s"
                )
                self._log_metrics({
                    "event": "train",
                    "step": self.current_step,
                    "train_loss": avg_train_loss,
                    "train_perplexity": ppl,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "tokens_per_sec": tok_sec,
                    "world_size": self.world_size,
                })
                accum_loss = 0.0
                logged_steps = 0
                tokens_processed = 0
                step_start_time = time.time()

            eval_due = self.config.eval_interval > 0 and self.current_step % self.config.eval_interval == 0
            save_due = self.config.save_interval > 0 and self.current_step % self.config.save_interval == 0

            if eval_due:
                if self.is_main:
                    eval_metrics = self.evaluate()
                    if eval_metrics:
                        val_loss = eval_metrics["val_loss"]
                        val_ppl = eval_metrics["val_perplexity"]
                        print(f"--> [EVAL] Step {self.current_step} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")
                        self._log_metrics({"event": "eval", "step": self.current_step, **eval_metrics})
                        if val_loss < self.best_val_loss:
                            self.best_val_loss = val_loss
                            best_dtype = self.precision if self.precision in {"float16", "bfloat16"} else None
                            # Save compact weights-only best.pt (no AdamW state) to stay inside Kaggle disk caps.
                            self.checkpoint_mgr.save_checkpoint(
                                self.raw_model,
                                None,
                                self.current_step,
                                val_loss,
                                self.raw_model.config,
                                self.config,
                                tag="best.pt",
                                include_rng_state=False,
                                weights_dtype=best_dtype,
                                extra={
                                    "best_val_loss": self.best_val_loss,
                                    "val_loss": val_loss,
                                    "weights_only_best": True,
                                },
                            )
                if self.is_ddp:
                    dist.barrier()

            if save_due:
                if self.is_main:
                    keep = max(1, int(getattr(self.config, "max_to_keep", 2)))
                    periodic_tag = "latest.pt" if keep == 1 else None
                    self.checkpoint_mgr.save_checkpoint(
                        self.raw_model,
                        self.optimizer,
                        self.current_step,
                        step_loss,
                        self.raw_model.config,
                        self.config,
                        tag=periodic_tag,
                        max_to_keep=keep,
                        extra={"best_val_loss": self.best_val_loss, "train_loss": step_loss},
                    )
                if self.is_ddp:
                    dist.barrier()

        if self.is_ddp:
            dist.barrier()

        latest_path = self.checkpoint_mgr.checkpoint_dir / "latest.pt"
        inference_path = self.checkpoint_mgr.checkpoint_dir / "model.pt"
        total_time = time.time() - start_time

        if self.is_main:
            latest_path = self.checkpoint_mgr.save_checkpoint(
                self.raw_model,
                self.optimizer,
                self.current_step,
                step_loss,
                self.raw_model.config,
                self.config,
                tag="latest.pt",
                extra={"best_val_loss": self.best_val_loss},
            )
            export_precision = self.config.precision if self.config.precision in {"float16", "bfloat16"} else "float32"
            inference_path = self.checkpoint_mgr.export_inference_model(
                self.raw_model,
                self.raw_model.config,
                self.checkpoint_mgr.checkpoint_dir / "model.pt",
                precision=export_precision,
            )
            total_time = time.time() - start_time
            self._log_metrics({
                "event": "complete",
                "step": self.current_step,
                "final_loss": step_loss,
                "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
                "elapsed_seconds": total_time,
                "tokens_processed": run_tokens,
                "world_size": self.world_size,
            })
            print("\n" + "=" * 70)
            print(f"  TRAINING COMPLETED: {self.current_step} steps in {total_time:.1f}s")
            print(f"  Latest Checkpoint Saved : {latest_path}")
            print(f"  Clean Model Export Saved: {inference_path}")
            print("=" * 70 + "\n")

        if self.is_ddp:
            dist.barrier()

        return {
            "final_step": self.current_step,
            "final_loss": step_loss,
            "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
            "latest_checkpoint": str(latest_path),
            "inference_model": str(inference_path),
            "metrics_file": str(self._metrics_path),
            "validation_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
        }
