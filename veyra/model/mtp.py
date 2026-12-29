from __future__ import annotations

from dataclasses import replace
import torch
import torch.nn as nn

from ..config.model_config import ModelConfig
from .normalization import RMSNorm
from .transformer import TransformerBlock


class MTPBlock(nn.Module):
    """Sequential shifted Multi-Token Prediction block (DeepSeek-V3 style).

    At prediction depth ``k`` the block fuses the previous depth's hidden
    state with the embedding of the ground-truth token already consumed, runs
    a lightweight Transformer block, and the model's shared LM head predicts
    the next shifted token. This replaces the old set of untied full-vocab
    linear heads, avoiding large dead vocab projections while making each MTP
    step a genuine sequential computation.
    """

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        hidden = config.hidden_size
        mtp_ffn = config.mtp_ffn_size or hidden
        mtp_cfg = replace(
            config,
            ffn_size=mtp_ffn,
            moe_num_experts=0,
            moe_top_k=1,
            moe_expert_ffn_size=None,
            unet_skip=False,
            value_residual=False,
            layer_scale_init=None,
            parallel_block=False,
            gradient_checkpointing=False,
            dynamic_ntk=False,
            mtp_num_heads=0,
            mtp_ffn_size=mtp_ffn,
        )
        self.norm_h = RMSNorm(hidden, eps=config.norm_eps)
        self.norm_e = RMSNorm(hidden, eps=config.norm_eps)
        self.fuse = nn.Linear(2 * hidden, hidden, bias=False)
        self.block = TransformerBlock(mtp_cfg, layer_idx=layer_idx)

    def forward(
        self,
        hidden: torch.Tensor,
        token_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fused = self.fuse(torch.cat((self.norm_h(hidden), self.norm_e(token_emb)), dim=-1))
        x = hidden + fused
        out, _ = self.block(
            x,
            cos=cos,
            sin=sin,
            position_ids=position_ids,
            past_key_value=None,
            use_cache=False,
        )
        return out
