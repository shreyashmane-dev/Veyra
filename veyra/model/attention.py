from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.model_config import ModelConfig
from .embeddings import apply_rotary_emb
from .normalization import RMSNorm


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeats Key or Value heads for Grouped-Query Attention (GQA).

    Args:
        x: [batch, num_kv_heads, seq_len, head_dim]
        n_rep: Number of repetitions (num_heads // num_kv_heads)
    """
    if n_rep == 1:
        return x
    batch, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)
    )


class CausalSelfAttention(nn.Module):
    """Causal Self-Attention supporting RoPE, Grouped-Query Attention (GQA), and KV caching."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_kv_heads

        # Linear projections without bias (modern standard)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.attn_dropout_p = float(config.attention_dropout)
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.sliding_window: int | None = getattr(config, "sliding_window", None)
        self.qk_norm = bool(getattr(config, "qk_norm", False))
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)

        # Track A+++: Qwen3-style sigmoid output gate on the attention output.
        self.attention_gating = bool(getattr(config, "attention_gating", False))
        if self.attention_gating:
            self.gate_proj = nn.Linear(
                self.hidden_size, self.num_heads * self.head_dim, bias=False
            )
        else:
            self.gate_proj = None

        # Track A+++: ResFormer value residual. One scalar per layer after the
        # first mixes the first layer's value projection into this layer's V.
        value_residual = bool(getattr(config, "value_residual", False))
        if value_residual and self.layer_idx > 0:
            init = float(getattr(config, "value_residual_init", 0.0))
            self.v_residual_weight = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        else:
            self.v_residual_weight = None

        # Runtime dynamic-NTK stores unrotated keys in the KV cache so past
        # keys can be re-rotated with the new frequency scaling.
        self.dynamic_ntk = bool(getattr(config, "dynamic_ntk", False))
        # Layer 0 exposes its raw V so later layers can mix it in.
        self.last_first_v: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        first_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        batch_size, seq_len, _ = x.shape

        # 1. Project Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Reshape into [batch, num_heads, seq_len, head_dim]
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 2b. Optional QK-Norm (stabilizes attention logits for higher LRs & faster convergence)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # 2c. Value residual: mix the first layer's V into this layer's V.
        if self.v_residual_weight is not None:
            if first_v is None:
                raise ValueError(
                    "value_residual is enabled but first_v was not provided to CausalSelfAttention"
                )
            v = v + self.v_residual_weight.to(v.dtype).view(1, 1, 1, 1) * first_v
        if self.layer_idx == 0 and bool(getattr(self.config, "value_residual", False)):
            # Save raw first-layer V for later layers; VeyraLM clears this right
            # after reading it so the graph/activation is not retained.
            self.last_first_v = v

        # 3-4. RoPE + KV cache handling.
        # Dynamic NTK uses length-dependent frequencies, so cached keys are
        # stored unrotated and re-rotated on every step with the current table.
        if self.dynamic_ntk:
            if past_key_value is not None:
                past_k, past_v = past_key_value
                past_len = past_k.shape[2]
                if position_ids is None:
                    positions = (
                        torch.arange(past_len, past_len + seq_len, device=x.device, dtype=torch.long)
                        .unsqueeze(0)
                        .expand(batch_size, -1)
                    )
                else:
                    positions = position_ids
                q = apply_rotary_emb(q, cos, sin, positions)
                k_raw = torch.cat((past_k, k), dim=2)
                past_pos = (
                    torch.arange(past_len, device=x.device, dtype=torch.long)
                    .unsqueeze(0)
                    .expand(batch_size, -1)
                )
                full_positions = torch.cat((past_pos, positions), dim=1)
                k = apply_rotary_emb(k_raw, cos, sin, full_positions)
                v = torch.cat((past_v, v), dim=2)
                new_past_kv = (k_raw, v) if use_cache else None
            else:
                q = apply_rotary_emb(q, cos, sin, position_ids)
                # Cache unrotated keys so later steps can re-rotate them with
                # the current dynamic-NTK frequency table.
                k_raw = k
                k = apply_rotary_emb(k_raw, cos, sin, position_ids)
                new_past_kv = (k_raw, v) if use_cache else None
        else:
            q = apply_rotary_emb(q, cos, sin, position_ids)
            k = apply_rotary_emb(k, cos, sin, position_ids)
            if past_key_value is not None:
                past_k, past_v = past_key_value
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)
            new_past_kv = (k, v) if use_cache else None

        # 5. Expand KV heads for Grouped-Query Attention if needed
        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)

        # 6. Fused Scaled Dot-Product Attention (FlashAttention on Ampere+, MemEfficient on T4/P100)
        drop_p = self.attn_dropout_p if self.training else 0.0
        kv_seq_len = k.shape[2]
        window = self.sliding_window

        if window is None:
            # Full causal attention fast path (no mask tensor needed).
            if past_key_value is None and seq_len > 1:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True
                )
            elif past_key_value is not None and seq_len == 1:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=False
                )
            else:
                q_idx = torch.arange(kv_seq_len - seq_len, kv_seq_len, device=x.device).unsqueeze(1)
                k_idx = torch.arange(kv_seq_len, device=x.device).unsqueeze(0)
                # Boolean mask where True = allowed to attend (PyTorch SDPA convention)
                allow_mask = (q_idx >= k_idx).unsqueeze(0).unsqueeze(0)
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=allow_mask, dropout_p=drop_p, is_causal=False
                )
        else:
            # Track A+: sliding-window local attention (Mistral / Longformer style).
            # Each query position may attend only to the last `window` keys.
            q_idx = torch.arange(kv_seq_len - seq_len, kv_seq_len, device=x.device).unsqueeze(1)
            k_idx = torch.arange(kv_seq_len, device=x.device).unsqueeze(0)
            allow_mask = (q_idx >= k_idx) & ((q_idx - k_idx) < window)
            allow_mask = allow_mask.unsqueeze(0).unsqueeze(0)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allow_mask, dropout_p=drop_p, is_causal=False
            )

        # 7. Aggregate values; optional sigmoid output gate; project output
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.num_heads * self.head_dim)
        if self.gate_proj is not None:
            out = out * torch.sigmoid(self.gate_proj(x))
        out = self.o_proj(out)
        out = self.resid_dropout(out)

        return out, new_past_kv
