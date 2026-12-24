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
```

Trainer features in `veyra/training/trainer.py`:

- AdamW with decoupled weight decay, linear warmup + cosine decay to `min_learning_rate`.
- Gradient accumulation and gradient clipping.
- Configurable precision (`float32`, `bfloat16`, `float16` with CUDA autocast +
  GradScaler; `float16` is rejected on CPU).
- NaN/Inf loss detection that aborts instead of corrupting state.
- Periodic evaluation on validation shards, best-checkpoint tracking, rolling
  step checkpoints controlled by `max_to_keep`.
- `metrics.jsonl`, `manifest.json`, session time guard (`max_time_seconds`),
  and atomic resume (weights, optimizer, step, RNG, best validation loss).
- Clean inference export to `model.pt` when a run completes.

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
