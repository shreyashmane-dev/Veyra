# VEYRA Training Guide

All training parameters are read from YAML configs under `configs/` and
validated by `veyra config validate`. Nothing is trained automatically on
import or startup.

## 1. Tokenizer and dataset preparation (custom track)

```bash
# Train the byte-level BPE tokenizer from a corpus file
python -m veyra.cli.main tokenizer train \
  --corpus data/raw/bootstrap_corpus.txt \
  --vocab-size 1024 \
  --output data/tokenizer

# Audit/prepare instruction data for SFT (validates, cleans, deduplicates,
# writes train/val/test JSONL + manifest.json)
python -m veyra.cli.main train prepare \
  --source data/raw/sft.jsonl \
  --output data/processed/sft

# Process tokenized pretraining mixture into train/val/test shards
python -m veyra.cli.main dataset process \
  --config configs/datasets/starter_corpus.yaml \
  --output data/shards
```

Dataset configs support `train_ratio`, `val_ratio` and `test_ratio`; test data
is never used for training. `dataset process` requires a tokenizer at the path
named in the config.

## 2. Custom pretraining (VEYRA-LM)

```bash
python -m veyra.cli.main train pretrain --config configs/training/pretrain_tiny.yaml
python -m veyra.cli.main train pretrain --config configs/training/pretrain_tiny.yaml --resume checkpoints/veyra_tiny/latest.pt

# Track A — advanced small Transformer (~127.3M params: QK-Norm, gated attention,
# value residual, runtime dynamic-NTK RoPE, logit soft-cap, sequential MTP blocks,
# GQA, SwiGLU, U-Net skips, embed scale, μP init/LR scaling).
python -m veyra.cli.main train pretrain --config configs/training/pretrain_track_a.yaml
# Track A MoE — sparse MoE (~365M total / ~126M active equivalent) and Track A Max (~335M):
python -m veyra.cli.main train pretrain --config configs/training/pretrain_track_a_moe.yaml
python -m veyra.cli.main train pretrain --config configs/training/pretrain_track_a_max.yaml
# Kaggle GPU variants (run in a notebook on a CUDA GPU):
#   python scripts/run_kaggle_pipeline.py --model track_a     --recipe auto --max-hours 10.5
#   python scripts/run_kaggle_pipeline.py --model track_a_moe --recipe auto --max-hours 10.5
#   python scripts/run_kaggle_pipeline.py --model track_a_max --recipe auto --max-hours 10.5
```

Track A training configs use a WSD schedule, short warmup, QK-Norm + logit
soft-cap + z-loss stabilizers, and AdamW (β2=0.95, weight decay 0.1, grad clip
1.0). Peak LRs are 1.5e-3 to 2e-3 (Track A Kaggle uses 2e-3 with gradient
accumulation 8 → 131K tokens/step on 2 GPUs at 1024 context; Track A MoE Kaggle
uses 1.5e-3 at 65K tokens/step). With μP enabled, 2D hidden matrices use
`learning_rate / (hidden_size / mup_base_width)` while embeddings/readout/1D
parameters stay at base LR; this is applied via optimizer param-group
`lr_mult` on every step, and initialization is scaled consistently.

Trainer features in `veyra/training/trainer.py`:

- AdamW with decoupled weight decay, linear warmup + cosine or WSD decay to
  `min_learning_rate`; μP param-group LR multipliers when `mup: true`.
- Gradient accumulation and gradient clipping.
- Optional EMA weights (`use_ema`, `ema_decay`): shadow weights updated after
  optimizer steps with standard early-step decay warmup, used for evaluation,
  `best.pt`, and `model.pt` export, and saved/resumed in checkpoints. EMA state
  is serialized in the training precision (fp16/bf16 on GPU) to limit checkpoint
  size. Enabled by default in the Track A local/Kaggle configs; off by default
  for larger Max/MoE configs to protect VRAM/disk (enable explicitly if room).
- Optional gradient-noise scale estimation (`gradient_noise_scale`,
  `gradient_noise_interval`, `gradient_noise_probe_elements`): snapshots a
  parameter subset per microbatch and logs estimated noise scale in tokens and
  ratio to global step tokens (`gradient_noise_scale_tokens`,
  `gradient_noise_ratio`). On DDP probe steps every microbatch runs under
  `no_sync()` and one explicit all-reduce averages the accumulated gradients
  before clipping/step, so microbatch gradient diffs stay local and are never
  compared against a partially reduced gradient. It is approximate and
  informational; it does not auto-change batch size.
- Train loss logging reports pure next-token `main_loss` so it is comparable to
  validation loss; `mtp_loss` and `moe_aux_loss` are logged separately and are
  still included in the backward objective during training.
- Configurable precision (`float32`, `bfloat16`, `float16` with CUDA autocast +
  GradScaler; `float16` is rejected on CPU).
- NaN/Inf loss detection that aborts instead of corrupting state.
- Periodic evaluation on validation shards, best-checkpoint tracking, rolling
  step checkpoints controlled by `max_to_keep`.
- `metrics.jsonl`, `manifest.json`, session time guard (`max_time_seconds`),
  and atomic resume (weights, optimizer, step, RNG, best validation loss, EMA).
- Clean inference export to `model.pt` when a run completes; training-only MTP
  blocks are stripped from the exported config/state dict.
- Kaggle disk safeguards: `latest.pt` keeps fp32 master weights so multi-session
  resumes never silently quantize them (only the compact `best.pt` and EMA
  shadow state use training precision when fp16/bf16); model export omits MTP
  blocks; the pipeline removes the duplicate release directory (unless a
  Hugging Face upload is requested) and, after creating the resume zip, deletes
  raw `latest.pt` when it is no longer needed (kept only as an SFT fallback if
  no `best.pt` exists).

Resume compatibility warning: `veyra_135m_v4` checkpoints (legacy `mtp_heads`
linear MTP heads) cannot be resumed into the new `veyra_track_a` config because
the state dict now contains `mtp_blocks`, value-residual, and attention-gating
parameters. Use a checkpoint from the same model config or start a fresh run.
The trainer raises an actionable `ValueError` describing this when state-dict
keys or shapes mismatch.

## 3. Custom SFT (VEYRA-Instruct)

```bash
python -m veyra.cli.main train sft \
  --base-checkpoint checkpoints/veyra_125m/model.pt \
  --tokenizer checkpoints/veyra_125m/tokenizer \
  --data data/processed/sft \
  --output checkpoints/veyra_instruct_125m \
  --max-steps 100
```

`SFTTrainer` masks prompt tokens so loss is computed only on assistant tokens,
validates non-empty label sequences, supports validation/best checkpoint,
metrics/manifest, resume, and refuses to run on an empty dataset. The Kaggle
script is `scripts/run_sft_pipeline.py` (now refuses to label a randomly
initialized model as instruct unless `--allow-random-init` is passed).

## 4. LoRA / QLoRA adapters (VEYRA-Adapter)

Configs:

- `configs/finetuning/qlora_qwen_0.5b.yaml` (default: QLoRA 4-bit, rank 16, alpha 32)
- `configs/finetuning/qlora_qwen_1.5b.yaml`
- `configs/finetuning/lora_qwen_0.5b.yaml`

```bash
# Requires a CUDA GPU and the optional finetune stack:
# pip install -e ".[finetune]"
# plus a Linux-compatible unsloth installation.
python -m veyra.cli.main train prepare --source data/raw/sft.jsonl --output data/processed/sft
python -m veyra.cli.main train qlora --config configs/finetuning/qlora_qwen_0.5b.yaml --dry-run
python -m veyra.cli.main train qlora --config configs/finetuning/qlora_qwen_0.5b.yaml
python -m veyra.cli.main adapter list
python -m veyra.cli.main adapter export veyra-adapter-0.5b adapters/veyra-adapter-0.5b.zip
```

The `--dry-run` plan reports dataset presence, GPU readiness, required/missing
packages and whether training can run locally. Actual training uses one
backend: Unsloth `FastLanguageModel` + TRL `SFTTrainer` + PEFT + bitsandbytes.
The trainer refuses to start when GPU or dependencies are missing. After
training, `AdapterManager` writes metadata and validates/export packages.

## 5. Kaggle / Colab

- `docs/kaggle_training.md` — Kaggle workflow for the custom VEYRA-LM track.
- `COLAB_TRAINING_GUIDE.md` — Colab workflow.
- `scripts/run_kaggle_pipeline.py`, `scripts/run_sft_pipeline.py` — pipeline
  runners used by the notebooks.
- Notebook generators: `scripts/build_kaggle_master_notebook.py`,
  `scripts/build_sft_notebook.py`.

## Environment status

The development machine has CPU-only PyTorch, no CUDA GPU, and lacks
`transformers`, `peft`, `trl`, `bitsandbytes`, `datasets` and `unsloth`.
CPU smoke tests for the custom Transformer and guarded dry-run paths pass, but
real GPU training and real QLoRA/LoRA runs were **not** executed here. Run
those on a CUDA machine (for example Kaggle/Colab) and check the actual logs
instead of assuming success.
