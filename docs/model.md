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

### Track A — advanced small Transformer

Three research-backed variants ship under `configs/models/`:

| Config | Shape | Params | Notes |
| --- | --- | --- | --- |
| `veyra_track_a.yaml` | 30L × 576d, 9Q/3KV, 8K vocab, 1024 ctx | **127.3M** (120.9M base + 6.4M MTP) | Efficient default |
| `veyra_track_a_moe.yaml` | 30L × 576d, 8 experts top-2, 8K vocab | **365.0M total / ~126M active equivalent** | Sparse capacity per FLOP |
| `veyra_track_a_max.yaml` | 24L × 1024d, 16Q/4KV, 16K vocab, 2048 ctx | **334.6M** (312.5M base + 22.0M MTP) | Scaled-up power |

All are fully config-driven and backward compatible (every feature is an
optional `ModelConfig` flag with safe defaults, so existing configs are
unchanged). Features:

| Flag | Feature | Inspiration |
| --- | --- | --- |
| `qk_norm: true` | Per-head RMSNorm on Q and K | Qwen3 / Gemma |
| `rope_scaling: linear \| ntk` + `rope_scaling_factor` | Optional static context extension | Llama-3 / YaRN |
| `dynamic_ntk: true`, `dynamic_ntk_max_factor: 4.0` | Runtime NTK RoPE: exact base frequencies up to `context_length`, then length-dependent NTK extension | YaRN / dynamic NTK |
| `logit_soft_cap: 30.0` | Soft-clip logits `cap*tanh(x/cap)` | Gemma 2 |
| `parallel_block: false` | Parallel attention+MLP residual | Gemma / PaLM |
| `gradient_checkpointing: false` | Activation recomputation | memory saving |
| `mtp_num_heads: 2-3`, `mtp_ffn_size`, `mtp_loss_coef: 0.3` | Sequential shifted MTP blocks sharing the main LM head (training only) | DeepSeek-V3 |
| `sliding_window: null` | Local sliding-window attention | Mistral / Longformer |
| `activation: relu2` | Squared-ReLU FFN | modded-nanogpt / nanochat |
| `embed_scale: true` | Embeddings × √hidden | Gemma |
| `layer_scale_init` | Optional LayerScale (disabled in Track A configs to avoid double residual shrink) | CaiT / Gemma |
| `moe_num_experts: 8`, `moe_top_k: 2`, `moe_capacity_factor: 1.25` | Sparse MoE FFN with fixed-shape capacity dispatch + load-balance aux loss | Switch / Mixtral / DeepSeek |
| `unet_skip: true` | U-Net skip connections (learnable scales) | modded-nanogpt / nanochat |
| `value_residual: true`, `value_residual_init: 0.0` | ResFormer value residual: later layers mix layer 0's V via a learnable scalar | ResFormer |
| `attention_gating: true` | Sigmoid output gate before `o_proj` | Qwen3 |
| `mup: true`, `mup_base_width: 256` | Width-aware init (input projections `1/√width_mult`, output residuals `1/width_mult`) and optimizer LR scaling | μP / Tensor Programs V |

`MTP` now uses sequential shifted `MTPBlock`s (`veyra/model/mtp.py`): each
block fuses the previous hidden state with the ground-truth next-token
embedding through a compact Transformer block with FFN width `mtp_ffn_size`,
then reuses the shared `lm_head`. This avoids the old per-head full-vocabulary
linear projections and makes MTP a genuine sequential computation. MTP and MoE
auxiliary losses are training-only and are reported separately (`mtp_loss`,
`moe_aux_loss` in metrics; `main_loss` is the pure next-token loss logged for
comparable train/val curves). The total loss used for backward includes them.
MTP blocks are stripped from inference exports (`model.pt`).

`dynamic_ntk` uses unscaled base RoPE frequencies while `total_len <=
context_length` and only applies runtime NTK theta scaling
(`factor ** (head_dim/(head_dim-2))`, factor capped at
`dynamic_ntk_max_factor`) once the sequence extends beyond the training
context. KV cache stores unrotated keys in this mode and re-rotates the full
cached key set with the current frequency table so decoding past the context
remains coherent. `dynamic_ntk` cannot be combined with static `rope_scaling`.
`MoEFeedForward` uses fixed-shape capacity dispatch so every expert executes on
every forward (no host synchronization and no unused-expert branches that break
DDP with `find_unused_parameters=False`); gradient checkpointing is
auto-disabled for MoE layers so the router auxiliary loss keeps its gradient.
U-Net skip scales and value-residual mixing scalars start at 0, so training
begins as the baseline model. `calculate_parameter_count()` matches the
instantiated parameter count for all variants (verified on CPU).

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
