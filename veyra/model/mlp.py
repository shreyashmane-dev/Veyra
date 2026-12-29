from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config.model_config import ModelConfig


class SwiGLUFeedForward(nn.Module):
    """SwiGLU Gated Linear Unit Feed-Forward Network.

    Formula:
        SwiGLU(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))

    SwiGLU provides superior representational capacity and smoother gradient dynamics
    compared to standard ReLU or GELU feed-forward layers.
    """

    def __init__(self, config: ModelConfig, ffn_size: int | None = None) -> None:
        super().__init__()
        size = ffn_size if ffn_size is not None else config.ffn_size
        self.gate_proj = nn.Linear(config.hidden_size, size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, size, bias=False)
        self.down_proj = nn.Linear(size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gated activation
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        out = self.down_proj(gated)
        return self.dropout(out)


class StandardFeedForward(nn.Module):
    """Standard GELU Feed-Forward Network fallback."""

    def __init__(self, config: ModelConfig, ffn_size: int | None = None) -> None:
        super().__init__()
        size = ffn_size if ffn_size is not None else config.ffn_size
        self.fc1 = nn.Linear(config.hidden_size, size)
        self.fc2 = nn.Linear(size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(F.gelu(self.fc1(x)))
        return self.dropout(self.fc2(x))


class ReLU2FeedForward(nn.Module):
    """Squared-ReLU Feed-Forward Network (modded-nanogpt / nanochat).

    ``ffn(x) = down(relu(up(x)) ** 2)`` with bias-free projections. Squared
    ReLU is a fast, sparse activation that was shown to converge faster than
    GELU/SwiGLU per FLOP in modern small-model speedruns.
    """

    def __init__(self, config: ModelConfig, ffn_size: int | None = None) -> None:
        super().__init__()
        size = ffn_size if ffn_size is not None else config.ffn_size
        self.up_proj = nn.Linear(config.hidden_size, size, bias=False)
        self.down_proj = nn.Linear(size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.up_proj(x))
        h = h * h
        out = self.down_proj(h)
        return self.dropout(out)


class MoEFeedForward(nn.Module):
    """Sparse Mixture-of-Experts FFN (Switch Transformer / DeepSeek style).

    Each token is routed by a linear router to its top-k experts among
    ``moe_num_experts`` dense FFNs; outputs are combined with normalized
    router weights. A Switch-style load-balancing auxiliary loss
    (``aux_loss_coef * num_experts * sum(frac_i * mean_prob_i)``) is stored on
    ``self.aux_loss`` during training and added to the total loss by the model.

    More total parameters at the same active compute per token -> higher
    model capacity without a proportional increase in FLOPs.
    """

    is_moe = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_experts = int(config.moe_num_experts)
        self.top_k = int(config.moe_top_k)
        self.hidden_size = config.hidden_size
        self.aux_loss_coef = float(getattr(config, "moe_aux_loss_coef", 0.01))
        self.capacity_factor = float(getattr(config, "moe_capacity_factor", 1.25))
        expert_size = getattr(config, "moe_expert_ffn_size", None) or config.ffn_size

        self.experts = nn.ModuleList(
            [build_dense_feed_forward(config, ffn_size=expert_size) for _ in range(self.num_experts)]
        )
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, hidden = x.shape
        flat = x.reshape(-1, hidden)
        n_tokens = flat.shape[0]

        router_logits = self.router(flat)  # [N, E]
        router_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_idx = torch.topk(router_probs, self.top_k, dim=-1)  # [N, k]
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Fixed-shape expert capacity dispatch (Switch Transformer style):
        # every expert always runs on a capacity-sized buffer, so there are no
        # host/GPU synchronization points (.any()) and no unused-parameter
        # branches that break DDP with find_unused_parameters=False.
        capacity = int(
            math.ceil((n_tokens * self.top_k / max(1, self.num_experts)) * self.capacity_factor)
        )
        capacity = max(1, min(capacity, n_tokens))
        flat_expert = topk_idx.reshape(-1)  # [N * k]
        flat_weights = topk_probs.reshape(-1)  # [N * k]
        token_indices = (
            torch.arange(n_tokens, device=x.device, dtype=torch.long)
            .unsqueeze(1)
            .expand(-1, self.top_k)
            .reshape(-1)
        )  # [N * k]

        out = torch.zeros_like(flat)
        zeros = torch.zeros_like(flat_weights)
        for expert_idx, expert in enumerate(self.experts):
            mask = flat_expert == expert_idx
            masked_weights = torch.where(mask, flat_weights, zeros)
            # Top-capacity slots for this expert; padded slots keep weight 0.
            sel_weights, sel_pos = torch.topk(masked_weights, k=capacity, dim=0)
            sel_tokens = token_indices[sel_pos]
            expert_out = expert(flat[sel_tokens]) * sel_weights.unsqueeze(-1)
            out = out.index_add(0, sel_tokens, expert_out)

        # Switch-style load-balancing auxiliary loss (training only).
        if self.training:
            with torch.no_grad():
                # Fraction of routed token-slots assigned to each expert.
                # one_hot avoids torch.bincount, keeping this fully device-native
                # (no host sync, CUDA-safe) under DDP.
                counts = F.one_hot(topk_idx.long(), num_classes=self.num_experts).sum(dim=(0, 1)).to(
                    router_probs.dtype
                )
                frac = counts / max(1.0, float(n_tokens * self.top_k))
            mean_prob = router_probs.mean(dim=0)
            self.aux_loss = self.aux_loss_coef * self.num_experts * (frac * mean_prob).sum()
        else:
            self.aux_loss = None

        return out.reshape(batch, seq_len, hidden)


def build_dense_feed_forward(config: ModelConfig, ffn_size: int | None = None) -> nn.Module:
    """Builds a dense FFN (SwiGLU / ReLU² / GELU) with an optional size override."""
    activation = config.activation.lower()
    if activation == "swiglu":
        return SwiGLUFeedForward(config, ffn_size=ffn_size)
    if activation == "relu2":
        return ReLU2FeedForward(config, ffn_size=ffn_size)
    return StandardFeedForward(config, ffn_size=ffn_size)


def build_feed_forward(config: ModelConfig, ffn_size: int | None = None) -> nn.Module:
    """Builds the layer FFN: sparse MoE when configured, otherwise a dense FFN."""
    if ffn_size is None and getattr(config, "moe_num_experts", 0) and config.moe_num_experts > 0:
        return MoEFeedForward(config)
    return build_dense_feed_forward(config, ffn_size=ffn_size)
