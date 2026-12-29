from __future__ import annotations

from contextlib import contextmanager, nullcontext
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

        # Track A+++: EMA weights (used for eval/best/export, and resumable).
        self.use_ema = bool(getattr(self.config, "use_ema", False))
        self.ema_decay = float(getattr(self.config, "ema_decay", 0.999))
        if self.use_ema and not (0.0 < self.ema_decay < 1.0):
            raise ValueError("ema_decay must satisfy 0 < ema_decay < 1")
        self.ema_state: dict[str, torch.Tensor] | None = None
        self.ema_updates = 0
        if self.use_ema:
            self._init_ema()

        # Track A+++: gradient noise scale estimation (McCandlish et al. 2018).
        self.gns_enabled = bool(getattr(self.config, "gradient_noise_scale", False))
        self.gns_interval = max(1, int(getattr(self.config, "gradient_noise_interval", 10)))
        self.last_grad_noise_scale_tokens: float | None = None
        self.last_grad_noise_ratio: float | None = None
        self._gns_probes: list[tuple[torch.nn.Parameter, int]] = []
        if self.gns_enabled:
            self._init_gns_probes()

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

    # ------------------------------------------------------- EMA / μP / GNS
    def _init_ema(self) -> None:
        self.ema_state = {
            name: param.detach().clone() for name, param in self.raw_model.named_parameters()
        }
        self.ema_updates = 0

    def _update_ema(self) -> None:
        if not self.use_ema or self.ema_state is None:
            return
        # Standard EMA warmup: early shadow tracks trained weights closely
        # instead of being dominated by random initialization.
        effective_decay = min(
            self.ema_decay, (1.0 + self.ema_updates) / (10.0 + self.ema_updates)
        )
        with torch.no_grad():
            for name, param in self.raw_model.named_parameters():
                shadow = self.ema_state.get(name)
                if shadow is None or shadow.shape != param.shape:
                    self.ema_state[name] = param.detach().clone()
                    continue
                if shadow.device != param.device or shadow.dtype != param.dtype:
                    shadow = shadow.to(device=param.device, dtype=param.dtype)
                    self.ema_state[name] = shadow
                shadow.mul_(effective_decay).add_(param.detach(), alpha=1.0 - effective_decay)
        self.ema_updates += 1

    @contextmanager
    def _ema_weights_ctx(self):
        """Temporarily swaps EMA shadow weights into the live model (no copy)."""
        if not self.use_ema or not self.ema_state:
            yield
            return
        swapped: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        for name, param in self.raw_model.named_parameters():
            shadow = self.ema_state.get(name)
            if shadow is not None and shadow.shape == param.shape:
                shadow_cast = shadow.to(device=param.device, dtype=param.dtype)
                self.ema_state[name] = shadow_cast
                old_data = param.data
                param.data = shadow_cast
                swapped.append((param, old_data))
        try:
            yield
        finally:
            for param, old_data in swapped:
                param.data = old_data

    def _ema_extra_payload(self) -> dict[str, Any]:
        if not self.use_ema or self.ema_state is None:
            return {}
        save_dtype = (
            torch.float16
            if self.precision == "float16"
            else (torch.bfloat16 if self.precision == "bfloat16" else torch.float32)
        )
        return {
            "ema_state_dict": {
                k: v.detach().to(device="cpu", dtype=save_dtype) for k, v in self.ema_state.items()
            },
            "ema_updates": int(self.ema_updates),
            "ema_decay": float(self.ema_decay),
        }

    def _init_gns_probes(self) -> None:
        budget = max(1, int(getattr(self.config, "gradient_noise_probe_elements", 1_000_000)))
        params = [(n, p) for n, p in self.raw_model.named_parameters() if p.requires_grad and p.numel() > 0]
        if not params:
            self._gns_probes = []
            return
        per_param = max(1, budget // len(params))
        self._gns_probes = [(p, min(p.numel(), per_param)) for _, p in params]

    def _snapshot_gns_probes(self) -> list[torch.Tensor]:
        snapshots: list[torch.Tensor] = []
        for param, take in self._gns_probes:
            if param.grad is None:
                snapshots.append(torch.zeros(take, device=param.device, dtype=param.dtype))
            else:
                snapshots.append(param.grad.reshape(-1)[:take].detach().clone())
        return snapshots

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
        try:
            self.raw_model.load_state_dict(payload["model_state_dict"])
        except RuntimeError as exc:
            message = str(exc)
            if "Missing key(s)" in message or "Unexpected key(s)" in message or "size mismatch" in message:
                raise ValueError(
                    "Checkpoint is incompatible with the configured model architecture. "
                    "This often happens when resuming an older architecture (for example "
                    "veyra_135m_v4 weights with legacy linear mtp_heads) into a newer Track A "
                    "config with different modules (mtp_blocks, value_residual, attention_gating). "
                    "Use a checkpoint from the same model config, or start a fresh run.\n"
                    f"Original load error: {message}"
                ) from exc
            raise
        if payload.get("optimizer_state_dict") is not None:
            try:
                self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            except (ValueError, RuntimeError) as exc:
                raise ValueError(
                    "Checkpoint optimizer state is incompatible with the current optimizer "
                    "parameter groups (for example, resuming a μP checkpoint with a different "
                    "mup setting). Use a matching training config or start a fresh run.\n"
                    f"Original optimizer load error: {exc}"
                ) from exc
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
        if self.use_ema:
            ema_payload = payload.get("ema_state_dict")
            if isinstance(ema_payload, dict):
                restored: dict[str, torch.Tensor] = {}
                for name, param in self.raw_model.named_parameters():
                    if name in ema_payload:
                        restored[name] = ema_payload[name].to(device=param.device, dtype=param.dtype).clone()
                    else:
                        restored[name] = param.detach().clone()
                self.ema_state = restored
                self.ema_updates = int(payload.get("ema_updates", 0))
            else:
                self._init_ema()
        if self.is_main:
            self._log_metrics({
                "event": "resumed",
                "checkpoint": str(p),
                "step": self.current_step,
                "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
            })
            print(f"--> Resumed training from step {self.current_step} ({p})")

    def _create_optimizer(self) -> torch.optim.AdamW:
        mup_enabled = bool(getattr(self.raw_model.config, "mup", False))
        if mup_enabled:
            base_width = max(1, int(getattr(self.raw_model.config, "mup_base_width", 256)))
            width_mult = max(1e-9, float(self.raw_model.config.hidden_size) / float(base_width))
            hidden_decay: list[torch.nn.Parameter] = []
            embed_decay: list[torch.nn.Parameter] = []
            nodecay_params: list[torch.nn.Parameter] = []
            for name, param in self.raw_model.named_parameters():
                if not param.requires_grad:
                    continue
                is_embed_or_head = ("tok_embeddings" in name) or ("lm_head" in name)
                if param.dim() >= 2:
                    if is_embed_or_head:
                        embed_decay.append(param)
                    else:
                        hidden_decay.append(param)
                else:
                    nodecay_params.append(param)
            groups = [
                {
                    "params": hidden_decay,
                    "weight_decay": self.config.weight_decay,
                    "lr_mult": 1.0 / width_mult,
                },
                {
                    "params": embed_decay,
                    "weight_decay": self.config.weight_decay,
                    "lr_mult": 1.0,
                },
                {"params": nodecay_params, "weight_decay": 0.0, "lr_mult": 1.0},
            ]
            groups = [g for g in groups if g["params"]]
        else:
            decay_params: list[torch.nn.Parameter] = []
            nodecay_params = []
            for _name, param in self.raw_model.named_parameters():
                if not param.requires_grad:
                    continue
                if param.dim() >= 2:
                    decay_params.append(param)
                else:
                    nodecay_params.append(param)
            groups = [
                {"params": decay_params, "weight_decay": self.config.weight_decay, "lr_mult": 1.0},
                {"params": nodecay_params, "weight_decay": 0.0, "lr_mult": 1.0},
            ]
            groups = [g for g in groups if g["params"]]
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
    def evaluate(self, max_batches: int | None = None, use_ema: bool | None = None) -> dict[str, float]:
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return {}
        if use_ema is None:
            use_ema = self.use_ema
        was_training = self.raw_model.training
        ctx = self._ema_weights_ctx() if use_ema else nullcontext()
        with ctx:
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
        accum_mtp_loss = 0.0
        accum_moe_loss = 0.0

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
                step_mtp_loss = 0.0
                step_moe_loss = 0.0
                accum_steps = max(1, int(self.config.gradient_accumulation_steps))
                measure_gns = self.gns_enabled and (self.current_step % self.gns_interval == 0)
                gns_micro_sum = torch.zeros((), device=self.device) if measure_gns else None
                # On GNS probe steps under DDP, keep every microbatch in no_sync
                # so per-microbatch gradient diffs are local gradients (never
                # mixed with a partially all-reduced final step). We then perform
                # one explicit global gradient average before clipping/step.
                gns_manual_ddp_sync = bool(measure_gns and self.is_ddp)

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
                    gns_snapshot = self._snapshot_gns_probes() if measure_gns else None
                    sync_ctx = (
                        self.model.no_sync()
                        if (
                            self.is_ddp
                            and (
                                gns_manual_ddp_sync
                                or _micro_step < self.config.gradient_accumulation_steps - 1
                            )
                        )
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
                    if measure_gns and gns_snapshot is not None and gns_micro_sum is not None:
                        with torch.no_grad():
                            for (param, take), before in zip(self._gns_probes, gns_snapshot):
                                if param.grad is not None:
                                    diff = param.grad.reshape(-1)[:take] - before
                                    gns_micro_sum = gns_micro_sum + diff.square().sum()
                    main_loss_tensor = (
                        output.main_loss if getattr(output, "main_loss", None) is not None else loss
                    )
                    step_loss += float(main_loss_tensor.detach().item()) / self.config.gradient_accumulation_steps
                    if getattr(output, "mtp_loss", None) is not None:
                        step_mtp_loss += (
                            float(output.mtp_loss.detach().item()) / self.config.gradient_accumulation_steps
                        )
                    if getattr(output, "moe_aux_loss", None) is not None:
                        step_moe_loss += (
                            float(output.moe_aux_loss.detach().item()) / self.config.gradient_accumulation_steps
                        )
                    batch_tokens = self._effective_token_count(input_ids, labels) * self.world_size
                    tokens_processed += batch_tokens
                    run_tokens += batch_tokens

                # On GNS probe steps under DDP all microbatches ran under
                # no_sync; finish the gradient reduction manually so the final
                # gradient matches normal DDP averaging.
                if gns_manual_ddp_sync:
                    for param in self.raw_model.parameters():
                        if param.grad is not None:
                            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                            param.grad.div_(self.world_size)

                # Estimate gradient noise scale while grads still share the same
                # AMP scaling factor as the per-microbatch probe snapshots.
                # micro_avg is averaged across all ranks' microbatches; full_val
                # is the squared norm of the globally averaged gradient.
                if measure_gns and gns_micro_sum is not None:
                    with torch.no_grad():
                        micro_total = gns_micro_sum.detach().clone()
                        if self.is_ddp:
                            dist.all_reduce(micro_total, op=dist.ReduceOp.SUM)
                            micro_avg = float(micro_total.item()) / float(
                                self.world_size * accum_steps
                            )
                        else:
                            micro_avg = float(micro_total.item()) / float(accum_steps)
                        full_sq = torch.zeros((), device=self.device)
                        for param, take in self._gns_probes:
                            if param.grad is not None:
                                full_sq = full_sq + param.grad.reshape(-1)[:take].square().sum()
                        full_val = float(full_sq.item())
                        micro_tokens = float(
                            self.effective_batch_size * int(self.raw_model.config.context_length)
                        )
                        if full_val > 0.0 and micro_avg > 0.0:
                            ratio = (float(accum_steps) ** 2) * micro_avg / full_val
                            noise_tokens = max(0.0, micro_tokens * (ratio - 1.0))
                            self.last_grad_noise_scale_tokens = noise_tokens
                            self.last_grad_noise_ratio = noise_tokens / max(1.0, float(global_tokens_per_step))
                        elif full_val > 0.0:
                            self.last_grad_noise_scale_tokens = 0.0
                            self.last_grad_noise_ratio = 0.0

                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.config.clip_grad_norm).item()
                )
                if self.is_main and self.config.max_grad_norm_warn > 0 and grad_norm > self.config.max_grad_norm_warn:
                    print(f"[WARN] Large grad norm at step {self.current_step}: {grad_norm:.2f}")

                lr = self.get_lr(self.current_step)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr * float(param_group.get("lr_mult", 1.0))
                if self.scaler is not None:
                    prev_scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    step_applied = not (self.scaler.get_scale() < prev_scale)
                else:
                    self.optimizer.step()
                    step_applied = True
                if step_applied:
                    self._update_ema()
                self.current_step += 1
                accum_loss += step_loss
                accum_mtp_loss += step_mtp_loss
                accum_moe_loss += step_moe_loss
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
                gns_suffix = ""
                if self.last_grad_noise_scale_tokens is not None:
                    gns_suffix = (
                        f" | GNS: {self.last_grad_noise_scale_tokens:,.0f}tok"
                        f" (x{(self.last_grad_noise_ratio or 0.0):.2f})"
                    )
                print(
                    f"Step {self.current_step:05d}/{self.config.max_steps:05d} | "
                    f"Train Loss: {avg_train_loss:.4f} | PPL: {ppl:.2f} | LR: {lr:.2e} | "
                    f"Grad: {grad_norm:.2f} | Tok/s: {tok_sec:,.0f} | ETA: {int(eta_sec)}s"
                    + gns_suffix
                )
                log_record: dict[str, Any] = {
                    "event": "train",
                    "step": self.current_step,
                    "train_loss": avg_train_loss,
                    "train_perplexity": ppl,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "tokens_per_sec": tok_sec,
                    "world_size": self.world_size,
                }
                avg_mtp_loss = accum_mtp_loss / max(1, logged_steps)
                avg_moe_loss = accum_moe_loss / max(1, logged_steps)
                if avg_mtp_loss != 0.0:
                    log_record["mtp_loss"] = avg_mtp_loss
                if avg_moe_loss != 0.0:
                    log_record["moe_aux_loss"] = avg_moe_loss
                if self.last_grad_noise_scale_tokens is not None:
                    log_record["gradient_noise_scale_tokens"] = self.last_grad_noise_scale_tokens
                    log_record["gradient_noise_ratio"] = self.last_grad_noise_ratio
                self._log_metrics(log_record)
                accum_loss = 0.0
                accum_mtp_loss = 0.0
                accum_moe_loss = 0.0
                logged_steps = 0
                tokens_processed = 0
                step_start_time = time.time()

            eval_due = self.config.eval_interval > 0 and self.current_step % self.config.eval_interval == 0
            save_due = self.config.save_interval > 0 and self.current_step % self.config.save_interval == 0

            if eval_due:
                if self.is_main:
                    eval_ctx = self._ema_weights_ctx() if self.use_ema else nullcontext()
                    with eval_ctx:
                        eval_metrics = self.evaluate(use_ema=False)
                        if eval_metrics:
                            val_loss = eval_metrics["val_loss"]
                            val_ppl = eval_metrics["val_perplexity"]
                            print(f"--> [EVAL] Step {self.current_step} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")
                            self._log_metrics({"event": "eval", "step": self.current_step, **eval_metrics})
                            if val_loss < self.best_val_loss:
                                self.best_val_loss = val_loss
                                best_dtype = self.precision if self.precision in {"float16", "bfloat16"} else None
                                # Save compact weights-only best.pt (no AdamW state) to stay inside Kaggle disk caps.
                                best_extra: dict[str, Any] = {
                                    "best_val_loss": self.best_val_loss,
                                    "val_loss": val_loss,
                                    "weights_only_best": True,
                                }
                                if self.use_ema:
                                    best_extra["ema_eval"] = True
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
                                    extra=best_extra,
                                )
                if self.is_ddp:
                    dist.barrier()

            if save_due:
                if self.is_main:
                    keep = max(1, int(getattr(self.config, "max_to_keep", 2)))
                    periodic_tag = "latest.pt" if keep == 1 else None
                    save_extra: dict[str, Any] = {
                        "best_val_loss": self.best_val_loss,
                        "train_loss": step_loss,
                    }
                    save_extra.update(self._ema_extra_payload())
                    self.checkpoint_mgr.save_checkpoint(
                        self.raw_model,
                        self.optimizer,
                        self.current_step,
                        step_loss,
                        self.raw_model.config,
                        self.config,
                        tag=periodic_tag,
                        max_to_keep=keep,
                        extra=save_extra,
                    )
                if self.is_ddp:
                    dist.barrier()

        if self.is_ddp:
            dist.barrier()

        latest_path = self.checkpoint_mgr.checkpoint_dir / "latest.pt"
        inference_path = self.checkpoint_mgr.checkpoint_dir / "model.pt"
        total_time = time.time() - start_time

        if self.is_main:
            final_extra: dict[str, Any] = {"best_val_loss": self.best_val_loss}
            final_extra.update(self._ema_extra_payload())
            latest_path = self.checkpoint_mgr.save_checkpoint(
                self.raw_model,
                self.optimizer,
                self.current_step,
                step_loss,
                self.raw_model.config,
                self.config,
                tag="latest.pt",
                extra=final_extra,
            )
            export_precision = self.config.precision if self.config.precision in {"float16", "bfloat16"} else "float32"
            export_ctx = self._ema_weights_ctx() if self.use_ema else nullcontext()
            with export_ctx:
                inference_path = self.checkpoint_mgr.export_inference_model(
                    self.raw_model,
                    self.raw_model.config,
                    self.checkpoint_mgr.checkpoint_dir / "model.pt",
                    precision=export_precision,
                )
            total_time = time.time() - start_time
            complete_record: dict[str, Any] = {
                "event": "complete",
                "step": self.current_step,
                "final_loss": step_loss,
                "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
                "elapsed_seconds": total_time,
                "tokens_processed": run_tokens,
                "world_size": self.world_size,
            }
            if self.use_ema:
                complete_record["ema_updates"] = self.ema_updates
            if self.last_grad_noise_scale_tokens is not None:
                complete_record["gradient_noise_scale_tokens"] = self.last_grad_noise_scale_tokens
            self._log_metrics(complete_record)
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
