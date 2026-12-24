# VEYRA Models

VEYRA has three model artifacts with distinct roles.

## VEYRA-LM (custom base Transformer)

VEYRA-LM is a decoder-only autoregressive language model implemented from
PyTorch primitives in `veyra/model/`:

- **RMSNorm** normalization.
- **RoPE** rotary positional embeddings.
- **Causal multi-head / grouped-query attention** (`num_kv_heads <= num_heads`)
  with key/value caching during generation.
- **SwiGLU** feed-forward layers (`activation: swiglu`); a standard MLP path
  exists when configured otherwise.
- Tied or untied embeddings per `tie_embeddings`.
- Config-driven architecture in `configs/models/veyra_*.yaml` (tiny, 125M,
  350M, 1B templates). Actual parameter counts and vocabulary size depend on
  the trained tokenizer/checkpoint, not only the YAML template.

Generation (`veyra/inference/engine.py`, `veyra/model/generation.py`) supports
greedy, temperature, top-k/top-p sampling, repetition penalty, stop tokens and
streaming callbacks. Chat formatting uses the tokenizer's special role tokens.

## VEYRA-Instruct (custom SFT)

VEYRA-Instruct is a VEYRA-LM checkpoint fine-tuned by `veyra/training/sft.py`
on prompt-masked instruction conversations (`<USER>`/`<ASSISTANT>` role tokens;
loss applies only to assistant targets). The SFT trainer adds validation loss,
best-checkpoint tracking, `metrics.jsonl`, `manifest.json`, resume support and
clean inference export. A checkpoint is only labeled instruct when its config
records `is_instruct: true` (set by SFT) or the path/provider explicitly says
so.

## VEYRA-Adapter (LoRA/QLoRA adapters)

VEYRA-Adapter is a PEFT adapter trained on a pretrained instruction model
(default `Qwen/Qwen2.5-0.5B-Instruct`) through a single backend:
**Unsloth `FastLanguageModel` + PEFT + TRL `SFTTrainer` + bitsandbytes**.
Configs live in `configs/finetuning/` (default `rank: 16`, `alpha: 32`,
4-bit NF4 QLoRA). Adapter packages contain `adapter_config.json`,
`adapter_model.safetensors` and a VEYRA metadata file; `AdapterManager`
supports listing, inspection, active-adapter tracking directory validation,
and zip/dir export with path-traversal protection.

## Checkpoints and provenance

`CheckpointManager` writes atomic version 2 payloads containing model config,
training config, step, loss/perplexity, optimizer state, RNG state (when
enabled), timestamps and optional metadata. Loading uses `weights_only=True` by
default; `--allow-unsafe-pickle` is required for legacy/v1 full-pickle files or
non-standard payloads. Checkpoints can be listed, inspected and pruned.

## Verified vs. unverified

- Verified in this repository/environment: CPU forward/generation smoke tests,
  checkpoint save/load, config validation, provider resolution, benchmark smoke
  suite, adapter manager metadata/export.
- Not verified here: real QLoRA/Unsloth training, Hugging Face downloads, GPU
  throughput and GPU-specific training paths (no CUDA GPU and optional
  dependencies are absent on the development machine). No model quality metric
  is claimed without a real run.
