from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config.model_config import ModelConfig
from .embeddings import precompute_rope_frequencies
from .mtp import MTPBlock
from .normalization import RMSNorm
from .transformer import TransformerBlock


@dataclass
class VeyraLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    # Separate loss terms for accurate logging (aux losses are training-only).
    main_loss: torch.Tensor | None = None
    mtp_loss: torch.Tensor | None = None
    moe_aux_loss: torch.Tensor | None = None


class VeyraLM(nn.Module):
    """VEYRA-LM: Autoregressive Decoder-Only Transformer Language Model.

    Engineered from scratch for the VEYRA personal AI ecosystem.
    Features:
    - Rotary Positional Embeddings (RoPE) with linear / NTK scaling or runtime
      dynamic-NTK extension beyond the pretraining context window
    - RMSNorm pre-normalization
    - Grouped-Query Attention (GQA) option, optional QK-Norm and output gating
    - Optional Sliding-Window local attention
    - SwiGLU / ReLU² / MoE feed-forward networks
    - Optional parallel attention+MLP block, U-Net skips, value residuals
    - Logit soft-capping, z-loss, embedding scaling, LayerScale
    - Sequential shifted Multi-Token Prediction (MTP) with shared LM head
    - Optional gradient checkpointing, μP width-aware initialization
    - Optional embedding and LM head weight tying
    - Numerical stabilization with scaled residual initialization
    - CrossEntropyLoss computation with target masking
    - KV-cache support for fast autoregressive generation
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Weight tying
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # Gemma-style embedding scaling: multiply token embeddings by sqrt(hidden).
        self.embed_scale = math.sqrt(config.hidden_size) if getattr(config, "embed_scale", False) else 1.0

        # Track A+: Sequential shifted Multi-Token Prediction blocks
        # (DeepSeek-V3 style) sharing the model's LM head (no extra vocab
        # projection parameters per prediction depth).
        mtp_count = int(getattr(config, "mtp_num_heads", 0) or 0)
        self.mtp_blocks = nn.ModuleList(
            [MTPBlock(config, layer_idx=config.num_layers + k) for k in range(mtp_count)]
        )

        # Track A++: U-Net style skip connections (modded-nanogpt / nanochat).
        self.unet_skip = bool(getattr(config, "unet_skip", False))
        n_pairs = config.num_layers // 2
        self.skip_scales = (
            nn.Parameter(torch.zeros(n_pairs)) if (self.unet_skip and n_pairs > 0) else None
        )

        # Runtime dynamic-NTK table cache (only latest length kept to avoid
        # unbounded cache growth during long generation).
        self._dynamic_rope_cache: tuple[tuple[str, int], torch.Tensor, torch.Tensor] | None = None

        # Precompute base RoPE frequencies (exact base theta; dynamic NTK
        # rescales only once total length exceeds context_length).
        cos, sin = precompute_rope_frequencies(
            dim=config.head_dim,
            max_seq_len=config.context_length,
            theta=config.rope_theta,
            scaling_factor=config.rope_scaling_factor,
            rope_scaling=config.rope_scaling,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Initialize weights
        self.apply(self._init_weights)

        # Apply residual projection scaling: 1 / sqrt(2 * num_layers)
        residual_scale = 1.0 / math.sqrt(2.0 * config.num_layers)

        def _scale_residual_out(mlp: nn.Module) -> None:
            experts = getattr(mlp, "experts", None)
            targets = experts if experts is not None else (mlp,)
            for mod in targets:
                if hasattr(mod, "down_proj"):
                    nn.init.normal_(
                        mod.down_proj.weight,
                        mean=0.0,
                        std=config.initializer_range * residual_scale,
                    )

        for layer in self.layers:
            nn.init.normal_(
                layer.self_attn.o_proj.weight,
                mean=0.0,
                std=config.initializer_range * residual_scale,
            )
            _scale_residual_out(layer.mlp)
        for mtp_block in self.mtp_blocks:
            nn.init.normal_(
                mtp_block.block.self_attn.o_proj.weight,
                mean=0.0,
                std=config.initializer_range * residual_scale,
            )
            _scale_residual_out(mtp_block.block.mlp)

        # Track A+++: μP width-aware initialization scaling.
        if bool(getattr(config, "mup", False)):
            self._apply_mup_init_scaling()

    def _apply_mup_init_scaling(self) -> None:
        """μP initialization: hidden inputs shrink as 1/sqrt(width_mult),
        residual/readout outputs shrink as 1/width_mult."""
        base = max(1, int(getattr(self.config, "mup_base_width", 256)))
        width_mult = float(self.config.hidden_size) / float(base)
        in_factor = 1.0 / math.sqrt(width_mult)
        out_factor = 1.0 / width_mult

        def scale_attn(attn: nn.Module) -> None:
            for name in ("q_proj", "k_proj", "v_proj", "gate_proj"):
                mod = getattr(attn, name, None)
                if isinstance(mod, nn.Linear):
                    with torch.no_grad():
                        mod.weight.mul_(in_factor)
            with torch.no_grad():
                attn.o_proj.weight.mul_(out_factor)

        def scale_dense_ffn(ffn: nn.Module) -> None:
            for name in ("gate_proj", "up_proj", "fc1"):
                mod = getattr(ffn, name, None)
                if isinstance(mod, nn.Linear):
                    with torch.no_grad():
                        mod.weight.mul_(in_factor)
            for name in ("down_proj", "fc2"):
                mod = getattr(ffn, name, None)
                if isinstance(mod, nn.Linear):
                    with torch.no_grad():
                        mod.weight.mul_(out_factor)

        def scale_ffn(ffn: nn.Module) -> None:
            experts = getattr(ffn, "experts", None)
            if experts is not None:
                for expert in experts:
                    scale_dense_ffn(expert)
                router = getattr(ffn, "router", None)
                if isinstance(router, nn.Linear):
                    with torch.no_grad():
                        router.weight.mul_(in_factor)
            else:
                scale_dense_ffn(ffn)

        for layer in self.layers:
            scale_attn(layer.self_attn)
            scale_ffn(layer.mlp)
        for mtp_block in self.mtp_blocks:
            with torch.no_grad():
                mtp_block.fuse.weight.mul_(in_factor)
            scale_attn(mtp_block.block.self_attn)
            scale_ffn(mtp_block.block.mlp)
        if not self.config.tie_embeddings:
            with torch.no_grad():
                self.lm_head.weight.mul_(out_factor)

    def _init_weights(self, module: nn.Module) -> None:
        """Initializes weights using standard normal distribution with configurable std."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """Returns the number of parameters in the model."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.tok_embeddings.weight.numel()
        return n_params

    @property
    def max_position_embeddings(self) -> int:
        """Maximum supported sequence length including dynamic-NTK extension."""
        if bool(getattr(self.config, "dynamic_ntk", False)):
            max_factor = float(getattr(self.config, "dynamic_ntk_max_factor", 1.0))
            return max(self.config.context_length, int(round(self.config.context_length * max_factor)))
        return self.config.context_length

    def _get_dynamic_rope(self, total_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        factor = min(
            float(total_len) / float(self.config.context_length),
            float(getattr(self.config, "dynamic_ntk_max_factor", 1.0)),
        )
        key = (str(device), total_len)
        if (
            self._dynamic_rope_cache is not None
            and self._dynamic_rope_cache[0] == key
        ):
            return self._dynamic_rope_cache[1], self._dynamic_rope_cache[2]
        cos, sin = precompute_rope_frequencies(
            dim=self.config.head_dim,
            max_seq_len=total_len,
            theta=self.config.rope_theta,
            scaling_factor=factor,
            rope_scaling="ntk",
            device=self.rope_cos.device,
        )
        self._dynamic_rope_cache = (key, cos, sin)
        return cos, sin

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        z_loss_coef: float = 0.0,
    ) -> VeyraLMOutput:
        batch_size, seq_len = input_ids.shape
        max_context = self.max_position_embeddings
        if seq_len > max_context:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds model context length ({max_context})"
            )

        past_len = 0
        if past_key_values is not None and past_key_values[0] is not None:
            past_len = int(past_key_values[0][0].shape[2])
        total_len = past_len + seq_len
        if total_len > max_context:
            raise ValueError(
                f"Total sequence length ({total_len}) exceeds model context length ({max_context})"
            )

        # Token embeddings (Track A++: optional Gemma-style sqrt(hidden) scaling)
        h = self.tok_embeddings(input_ids) * self.embed_scale

        # Retrieve RoPE tables: base frequencies up to context_length, then
        # runtime dynamic-NTK scaling for longer sequences.
        cos = self.rope_cos
        sin = self.rope_sin
        dynamic_ntk = bool(getattr(self.config, "dynamic_ntk", False))
        if dynamic_ntk and total_len > self.config.context_length:
            cos, sin = self._get_dynamic_rope(total_len, input_ids.device)

        # Infer offset position_ids when decoding with KV cache.
        if position_ids is None and past_key_values is not None and past_key_values[0] is not None:
            position_ids = (
                torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        # Forward through transformer blocks (Track A: optional activation
        # checkpointing trades compute for GPU memory during training).
        # MoE layers compute router aux loss as a side output, so skip
        # checkpointing when MoE is active to keep that loss differentiable.
        new_past_kvs = [] if use_cache else None
        has_moe = any(getattr(layer.mlp, "is_moe", False) for layer in self.layers)
        value_residual_enabled = bool(getattr(self.config, "value_residual", False))
        use_ckpt = (
            self.training
            and not use_cache
            and not has_moe
            and bool(getattr(self.config, "gradient_checkpointing", False))
        )
        unet_skips = [] if (self.unet_skip and self.skip_scales is not None) else None
        n_layers = len(self.layers)
        mid = n_layers // 2
        first_v: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            layer_past_kv = past_key_values[i] if past_key_values is not None else None

            def _layer_forward(hidden, cos=cos, sin=sin, pos=position_ids, pk=layer_past_kv, fv=first_v):
                return layer(
                    hidden,
                    cos=cos,
                    sin=sin,
                    position_ids=pos,
                    past_key_value=pk,
                    use_cache=use_cache,
                    first_v=fv,
                )[0]

            # Keep layer 0's graph intact when value residual is enabled so
            # later layers can backprop into the first-layer V projection.
            do_ckpt = use_ckpt and not (value_residual_enabled and i == 0)
            if do_ckpt:
                h = checkpoint(_layer_forward, h, use_reentrant=False)
            else:
                h, updated_kv = layer(
                    h,
                    cos=cos,
                    sin=sin,
                    position_ids=position_ids,
                    past_key_value=layer_past_kv,
                    use_cache=use_cache,
                    first_v=first_v,
                )
                if use_cache and updated_kv is not None:
                    new_past_kvs.append(updated_kv)

            if value_residual_enabled and i == 0:
                first_v = layer.self_attn.last_first_v
                # Drop the module-level reference; first_v is kept only for
                # the duration of this forward pass and must not pin the graph.
                layer.self_attn.last_first_v = None

            # Track A++: U-Net skip from an early layer into a symmetric late layer.
            if unet_skips is not None:
                if i < mid:
                    unet_skips.append(h)
                elif i >= n_layers - mid:
                    skip_idx = n_layers - 1 - i
                    if 0 <= skip_idx < len(unet_skips):
                        h = h + self.skip_scales[skip_idx] * unet_skips[skip_idx]

        # Collect MoE load-balancing auxiliary losses (if any).
        moe_aux_loss = None
        for layer in self.layers:
            layer_aux = getattr(layer.mlp, "aux_loss", None)
            if layer_aux is not None:
                moe_aux_loss = layer_aux if moe_aux_loss is None else moe_aux_loss + layer_aux

        # Preserve the pre-final-norm hidden state for shifted MTP blocks
        # (each MTPBlock applies its own RMSNorm to hidden and target emb).
        h_mtp_base = h

        # Final RMSNorm
        h = self.norm(h)

        # Project to vocabulary logits
        logits = self.lm_head(h)

        # Track A: logit soft-capping (Gemma 2) clamps logits to ~[-cap, cap]
        soft_cap = getattr(self.config, "logit_soft_cap", None)
        if soft_cap is not None and soft_cap > 0:
            logits = soft_cap * torch.tanh(logits / soft_cap)

        # Loss calculation in FP32 for numerical stability (TinyLlama / LitGPT / SmolLM best practice)
        loss = None
        main_loss = None
        mtp_loss = None
        if labels is not None:
            logits_fp32 = logits.float()
            token_loss = F.cross_entropy(
                logits_fp32.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
            if z_loss_coef > 0.0:
                flat_labels = labels.view(-1)
                valid_mask = flat_labels != -100
                if valid_mask.any():
                    log_z = torch.logsumexp(logits_fp32.view(-1, self.config.vocab_size)[valid_mask], dim=-1)
                    token_loss = token_loss + z_loss_coef * (log_z.pow(2).mean())
            main_loss = token_loss
            loss = token_loss

            # Track A++: add Mixture-of-Experts load-balancing auxiliary loss.
            if moe_aux_loss is not None:
                loss = loss + moe_aux_loss

            # Track A+: Sequential shifted Multi-Token Prediction loss
            # (DeepSeek-V3 style) using the shared LM head.
            if (
                len(self.mtp_blocks) > 0
                and not use_cache
                and self.training
                and seq_len > 1
            ):
                mtp_coef = float(getattr(self.config, "mtp_loss_coef", 0.3))
                h_mtp = h_mtp_base[:, :-1]
                prev_tok = labels[:, :-1].clamp(min=0).long()
                targets = labels[:, 1:]
                pos_mtp = position_ids[:, :-1] if position_ids is not None else None
                depth_losses: list[torch.Tensor] = []
                for depth_idx, block in enumerate(self.mtp_blocks):
                    if h_mtp.shape[1] <= 0:
                        break
                    tok_emb = self.tok_embeddings(prev_tok) * self.embed_scale
                    h_mtp = block(
                        h_mtp,
                        tok_emb,
                        cos=cos,
                        sin=sin,
                        position_ids=pos_mtp,
                    )
                    mtp_logits = self.lm_head(h_mtp)
                    if soft_cap is not None and soft_cap > 0:
                        mtp_logits = soft_cap * torch.tanh(mtp_logits / soft_cap)
                    mtp_logits = mtp_logits.float()
                    valid_count = (targets != -100).sum().clamp_min(1)
                    depth_loss = F.cross_entropy(
                        mtp_logits.reshape(-1, self.config.vocab_size),
                        targets.reshape(-1).long(),
                        ignore_index=-100,
                        reduction="sum",
                    ) / valid_count
                    depth_losses.append(depth_loss)
                    if depth_idx + 1 < len(self.mtp_blocks):
                        h_mtp = h_mtp[:, :-1]
                        prev_tok = targets[:, :-1].clamp(min=0).long()
                        targets = targets[:, 1:]
                        if pos_mtp is not None:
                            pos_mtp = pos_mtp[:, :-1]
                if depth_losses:
                    mtp_loss = torch.stack(depth_losses).mean()
                    loss = loss + mtp_coef * mtp_loss

        return VeyraLMOutput(
            logits=logits,
            loss=loss,
            past_key_values=new_past_kvs,
            main_loss=main_loss,
            mtp_loss=mtp_loss,
            moe_aux_loss=moe_aux_loss,
        )
