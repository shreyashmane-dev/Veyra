from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict
import yaml


@dataclass
class ModelConfig:
    """Configuration for VEYRA-LM decoder-only Transformer architecture."""

    model_name: str = "veyra-tiny"
    version: str = "0.1.0"
    vocab_size: int = 4096
    context_length: int = 256
    hidden_size: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 8  # Set < num_heads for Grouped-Query Attention (GQA)
    ffn_size: int = 688    # 256 * 8/3 ≈ 682 -> 688 for SwiGLU standard ratio
    activation: str = "swiglu"  # "swiglu" or "gelu"
    normalization: str = "rmsnorm"  # "rmsnorm" or "layernorm"
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    tie_embeddings: bool = True
    initializer_range: float = 0.02
    precision: str = "float32"  # "float32", "bfloat16", "float16"
    is_instruct: bool = False
    qk_norm: bool = False  # Per-head RMSNorm on Q and K (modded-nanogpt / Gemma / Qwen3)

    # --- Track A advanced architecture options (research-backed small LLM) ---
    # RoPE context extension: None | "linear" (scale frequencies by 1/factor to
    # extend effective context), factor > 1 extends context window.
    rope_scaling: str | None = None
    rope_scaling_factor: float = 1.0
    # Parallel attention + MLP block (Gemma/PaLM style): attention and MLP run
    # in parallel and their outputs are summed into the residual stream.
    parallel_block: bool = False
    # Logit soft-capping (Gemma 2): clamp logits to +/- cap before loss to
    # stabilize training at higher learning rates.
    logit_soft_cap: float | None = None
    # Activation checkpointing to trade compute for GPU memory on long context.
    gradient_checkpointing: bool = False

    # --- Track A+ advanced options (iteration 2) ---
    # Multi-Token Prediction (MTP, DeepSeek-V3 style): extra lightweight linear
    # heads predict future tokens at offsets 1..mtp_num_heads from the final
    # hidden state, adding a self-supervised auxiliary loss. Improves long-range
    # dependencies and planning. 0 disables it.
    mtp_num_heads: int = 0
    mtp_loss_coef: float = 0.3
    # Sliding-window local attention (Mistral / Longformer style): each token
    # attends only to the last `sliding_window` tokens. None = full causal.
    sliding_window: int | None = None

    # --- Track A++ advanced options (iteration 3) ---
    # Mixture-of-Experts FFN (Switch Transformer / DeepSeek style): sparse
    # top-k routing over num_experts expert FFNs. 0 disables (dense FFN).
    # More total parameters at the same active compute -> more power per FLOP.
    moe_num_experts: int = 0
    moe_top_k: int = 1
    moe_expert_ffn_size: int | None = None  # default: ffn_size
    moe_aux_loss_coef: float = 0.01  # load-balancing auxiliary loss weight
    # Gemma-style embedding scaling: multiply token embeddings by sqrt(hidden).
    embed_scale: bool = False
    # Per-channel learnable residual scaling (LayerScale). None disables.
    layer_scale_init: float | None = None
    # U-Net style skip connections (modded-nanogpt / nanochat): early-layer
    # hidden states are added into symmetric late layers with learnable scales.
    unet_skip: bool = False

    # --- Track A+++ options (iteration 4) ---
    # Value residual (ResFormer): each layer after the first mixes the first
    # layer's value projection into its own value via a learnable scalar.
    value_residual: bool = False
    value_residual_init: float = 0.0
    # Maximal Update Parameterization (μP): width-aware init + optimizer LR
    # scaling for hyperparameter transfer across widths.
    mup: bool = False
    mup_base_width: int = 256
    # Gated attention output (Qwen3-style sigmoid gate before output proj).
    attention_gating: bool = False
    # Runtime dynamic-NTK RoPE: use base frequencies up to context_length, then
    # dynamically scale theta by (total_len / context_length) for longer inputs.
    dynamic_ntk: bool = False
    dynamic_ntk_max_factor: float = 4.0
    # Capacity factor for fixed-shape MoE dispatch (>=1.0; 1.25 keeps padding
    # low while avoiding dynamic shapes / DDP unused-expert errors).
    moe_capacity_factor: float = 1.25
    # FFN width inside each sequential MTP block. None -> hidden_size.
    mtp_ffn_size: int | None = None

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.rope_scaling is not None and self.rope_scaling not in {"linear", "ntk"}:
            raise ValueError(
                f"rope_scaling must be None, 'linear', or 'ntk', got {self.rope_scaling!r}"
            )
        if self.rope_scaling_factor <= 0:
            raise ValueError("rope_scaling_factor must be > 0")
        if self.mtp_num_heads < 0:
            raise ValueError("mtp_num_heads must be >= 0")
        if self.sliding_window is not None and self.sliding_window < 1:
            raise ValueError("sliding_window must be >= 1 or None")
        if self.moe_num_experts < 0:
            raise ValueError("moe_num_experts must be >= 0")
        if self.moe_num_experts > 0 and not (1 <= self.moe_top_k <= self.moe_num_experts):
            raise ValueError("moe_top_k must satisfy 1 <= moe_top_k <= moe_num_experts")
        if self.moe_expert_ffn_size is not None and self.moe_expert_ffn_size < 1:
            raise ValueError("moe_expert_ffn_size must be >= 1 or None")
        if self.layer_scale_init is not None and self.layer_scale_init <= 0:
            raise ValueError("layer_scale_init must be > 0 or None")
        if self.mup_base_width <= 0:
            raise ValueError("mup_base_width must be > 0")
        if self.dynamic_ntk_max_factor < 1.0:
            raise ValueError("dynamic_ntk_max_factor must be >= 1.0")
        if self.moe_capacity_factor < 1.0:
            raise ValueError("moe_capacity_factor must be >= 1.0")
        if self.mtp_ffn_size is not None and self.mtp_ffn_size < 1:
            raise ValueError("mtp_ffn_size must be >= 1 or None")
        if self.dynamic_ntk and self.rope_scaling is not None:
            raise ValueError(
                "dynamic_ntk uses unscaled base RoPE up to context_length and cannot be "
                "combined with static rope_scaling; set rope_scaling: null"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def calculate_parameter_count(self) -> dict[str, int]:
        """Calculates theoretical parameter counts for this architecture."""
        # 1. Embedding: vocab_size * hidden_size
        embed_params = self.vocab_size * self.hidden_size

        # 2. Attention per layer:
        # Q: hidden_size * (num_heads * head_dim) = hidden_size^2
        # K: hidden_size * (num_kv_heads * head_dim)
        # V: hidden_size * (num_kv_heads * head_dim)
        # O: (num_heads * head_dim) * hidden_size = hidden_size^2
        q_proj = self.hidden_size * (self.num_heads * self.head_dim)
        k_proj = self.hidden_size * (self.num_kv_heads * self.head_dim)
        v_proj = self.hidden_size * (self.num_kv_heads * self.head_dim)
        o_proj = (self.num_heads * self.head_dim) * self.hidden_size
        attn_params_per_layer = q_proj + k_proj + v_proj + o_proj
        if self.attention_gating:
            # Sigmoid output gate: hidden_size -> num_heads * head_dim.
            attn_params_per_layer += self.hidden_size * (self.num_heads * self.head_dim)

        # 3. FFN per layer:
        # For SwiGLU: gate_proj (h->ffn), up_proj (h->ffn), down_proj (ffn->h)
        # 3 * hidden_size * ffn_size
        # For standard MLP / ReLU²: 2 * hidden_size * ffn_size
        if self.activation.lower() == "swiglu":
            dense_ffn_params_per_layer = 3 * self.hidden_size * self.ffn_size
        else:
            dense_ffn_params_per_layer = 2 * self.hidden_size * self.ffn_size

        if self.moe_num_experts > 0:
            expert_size = self.moe_expert_ffn_size or self.ffn_size
            if self.activation.lower() == "swiglu":
                expert_params = 3 * self.hidden_size * expert_size
            else:
                expert_params = 2 * self.hidden_size * expert_size
            router_params = self.hidden_size * self.moe_num_experts
            ffn_params_per_layer = router_params + self.moe_num_experts * expert_params
        else:
            ffn_params_per_layer = dense_ffn_params_per_layer

        # 4. Normalization per layer (pre-attn norm + pre-ffn norm + optional QK-Norm):
        # RMSNorm has 1 scale parameter per dimension (no bias)
        norm_params_per_layer = 2 * self.hidden_size
        if self.qk_norm:
            norm_params_per_layer += 2 * self.head_dim

        # LayerScale: two learnable per-channel scales per layer (attn + mlp).
        layerscale_params_per_layer = (2 * self.hidden_size) if self.layer_scale_init is not None else 0

        layer_params = (
            attn_params_per_layer + ffn_params_per_layer + norm_params_per_layer + layerscale_params_per_layer
        ) * self.num_layers

        # 5. Final norm:
        final_norm_params = self.hidden_size

        # 6. LM Head:
        # If tied, 0 additional unique parameters; if untied: vocab_size * hidden_size
        lm_head_params = 0 if self.tie_embeddings else (self.vocab_size * self.hidden_size)

        # 7. Sequential shifted Multi-Token Prediction blocks (DeepSeek-V3 style).
        # Each MTPBlock = norm_h + norm_e + fuse(2H -> H) + one TransformerBlock
        # with dense FFN width (mtp_ffn_size or hidden_size) and shared lm_head.
        mtp_count = int(self.mtp_num_heads or 0)
        if mtp_count > 0:
            mtp_ffn = self.mtp_ffn_size or self.hidden_size
            if self.activation.lower() == "swiglu":
                mtp_ffn_params = 3 * self.hidden_size * mtp_ffn
            else:
                mtp_ffn_params = 2 * self.hidden_size * mtp_ffn
            qk_norm_params = (2 * self.head_dim) if self.qk_norm else 0
            per_mtp_block = (
                2 * self.hidden_size  # MTPBlock.norm_h + norm_e
                + 2 * self.hidden_size * self.hidden_size  # fuse: 2H -> H
                + attn_params_per_layer  # TransformerBlock attention (incl. gating)
                + qk_norm_params
                + mtp_ffn_params
                + 2 * self.hidden_size  # TransformerBlock input_norm + post_attention_norm
            )
            mtp_params = mtp_count * per_mtp_block
        else:
            mtp_params = 0

        # 8. Value residual (ResFormer): one scalar mixing weight per layer after
        # the first, plus the U-Net skip scales.
        value_residual_params = max(0, self.num_layers - 1) if self.value_residual else 0
        unet_skip_params = (self.num_layers // 2) if self.unet_skip else 0

        total_params = (
            embed_params
            + layer_params
            + final_norm_params
            + lm_head_params
            + mtp_params
            + value_residual_params
            + unet_skip_params
        )

        return {
            "embedding": embed_params,
            "layers": layer_params,
            "final_norm": final_norm_params,
            "lm_head": lm_head_params,
            "mtp": mtp_params,
            "value_residual": value_residual_params,
            "unet_skip": unet_skip_params,
            "total": total_params,
            "trainable": total_params,
        }

    def estimate_memory_mb(self, precision: str | None = None) -> dict[str, float]:
        """Estimate model weights memory footprint in megabytes."""
        prec = (precision or self.precision).lower()
        bytes_per_param = 4
        if prec in ("float16", "bfloat16", "fp16", "bf16"):
            bytes_per_param = 2
        elif prec in ("int8", "qint8"):
            bytes_per_param = 1

        params = self.calculate_parameter_count()["total"]
        weights_mb = (params * bytes_per_param) / (1024 * 1024)
        # Training memory with AdamW: weights (2/4B) + grads (4B) + adam m (4B) + adam v (4B)
        adam_train_mb = (params * (bytes_per_param + 4 + 4 + 4)) / (1024 * 1024)

        return {
            "weights_mb": round(weights_mb, 2),
            "training_optimizer_mb": round(adam_train_mb, 2),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
