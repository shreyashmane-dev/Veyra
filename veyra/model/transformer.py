from __future__ import annotations

import torch
import torch.nn as nn

from ..config.model_config import ModelConfig
from .attention import CausalSelfAttention
from .mlp import build_feed_forward
from .normalization import RMSNorm


class TransformerBlock(nn.Module):
    """Pre-normalized Transformer decoder block.

    Supports both the classic sequential attention->MLP layout and the Track A
    parallel block (Gemma / PaLM style) where attention and MLP run in parallel
    on the same normed input and their outputs are summed into the residual
    stream. The parallel layout improves compute density on small models.
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.parallel_block = bool(getattr(config, "parallel_block", False))

        # Track A++: optional per-channel LayerScale (CaiT / Gemma style).
        self.layer_scale_init = getattr(config, "layer_scale_init", None)
        if self.layer_scale_init is not None:
            self.attn_gamma = nn.Parameter(
                torch.full((config.hidden_size,), float(self.layer_scale_init))
            )
            self.mlp_gamma = nn.Parameter(
                torch.full((config.hidden_size,), float(self.layer_scale_init))
            )
        else:
            self.attn_gamma = None
            self.mlp_gamma = None

        self.input_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.self_attn = CausalSelfAttention(config, layer_idx=layer_idx)
        self.post_attention_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = build_feed_forward(config)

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
        if self.parallel_block:
            # Track A parallel block: attention and MLP in parallel, summed.
            norm_x = self.input_norm(x)
            attn_out, new_past_kv = self.self_attn(
                norm_x,
                cos=cos,
                sin=sin,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                first_v=first_v,
            )
            mlp_out = self.mlp(self.post_attention_norm(norm_x))
            if self.attn_gamma is not None:
                attn_out = attn_out * self.attn_gamma
                mlp_out = mlp_out * self.mlp_gamma
            x = x + attn_out + mlp_out
            return x, new_past_kv

        # Classic sequential pre-norm block: attention then MLP, each with
        # its own residual connection.
        norm_x = self.input_norm(x)
        attn_out, new_past_kv = self.self_attn(
            norm_x,
            cos=cos,
            sin=sin,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            first_v=first_v,
        )
        if self.attn_gamma is not None:
            attn_out = attn_out * self.attn_gamma
        x = x + attn_out

        norm_x = self.post_attention_norm(x)
        mlp_out = self.mlp(norm_x)
        if self.mlp_gamma is not None:
            mlp_out = mlp_out * self.mlp_gamma
        x = x + mlp_out

        return x, new_past_kv
