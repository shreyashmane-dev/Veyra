import math
import unittest
import torch

from veyra.config.model_config import ModelConfig
from veyra.model.attention import CausalSelfAttention
from veyra.model.embeddings import apply_rotary_emb, precompute_rope_frequencies
from veyra.model.generation import GenerationEngine, sample_next_token
from veyra.model.mlp import SwiGLUFeedForward
from veyra.model.model import VeyraLM
from veyra.model.normalization import RMSNorm


class TestVeyraModel(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.tiny_config = ModelConfig(
            model_name="test-tiny",
            vocab_size=128,
            context_length=32,
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=4,
            ffn_size=172,
            activation="swiglu",
            normalization="rmsnorm",
            tie_embeddings=True,
        )

    def test_rmsnorm(self) -> None:
        norm = RMSNorm(dim=64)
        x = torch.randn(2, 8, 64)
        out = norm(x)
        self.assertEqual(out.shape, x.shape)
        # Verify RMS of output is approximately 1.0 (with weight=1.0)
        rms = torch.sqrt(torch.mean(out.pow(2), dim=-1))
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-3))

    def test_rope_frequencies_and_rotation(self) -> None:
        cos, sin = precompute_rope_frequencies(dim=16, max_seq_len=32)
        self.assertEqual(cos.shape, (32, 8))
        self.assertEqual(sin.shape, (32, 8))

        q = torch.randn(2, 4, 10, 16)
        rotated = apply_rotary_emb(q, cos, sin)
        self.assertEqual(rotated.shape, q.shape)

    def test_causal_masking_property(self) -> None:
        """Crucial test: token at position t must NOT depend on any token at position > t."""
        attn = CausalSelfAttention(self.tiny_config)
        attn.eval()
        cos, sin = precompute_rope_frequencies(
            dim=self.tiny_config.head_dim,
            max_seq_len=self.tiny_config.context_length,
        )

        x1 = torch.randn(1, 4, self.tiny_config.hidden_size)
        x2 = x1.clone()
        # Modify only the last token in x2
        x2[:, -1, :] = torch.randn(1, self.tiny_config.hidden_size)

        out1, _ = attn(x1, cos=cos, sin=sin)
        out2, _ = attn(x2, cos=cos, sin=sin)

        # Output at positions 0, 1, 2 must be EXACTLY identical between x1 and x2
        self.assertTrue(
            torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-6),
            "Future tokens leaked into past positions! Causal mask violation.",
        )
        # Output at position 3 must differ
        self.assertFalse(torch.allclose(out1[:, -1, :], out2[:, -1, :]))

    def test_swiglu_mlp(self) -> None:
        mlp = SwiGLUFeedForward(self.tiny_config)
        x = torch.randn(2, 8, self.tiny_config.hidden_size)
        out = mlp(x)
        self.assertEqual(out.shape, x.shape)

    def test_model_forward_and_loss(self) -> None:
        model = VeyraLM(self.tiny_config)
        input_ids = torch.randint(0, self.tiny_config.vocab_size, (2, 16))

        # Forward without labels
        out = model(input_ids)
        self.assertEqual(out.logits.shape, (2, 16, self.tiny_config.vocab_size))
        self.assertIsNone(out.loss)

        # Forward with labels
        labels = torch.randint(0, self.tiny_config.vocab_size, (2, 16))
        out_with_loss = model(input_ids, labels=labels)
        self.assertIsNotNone(out_with_loss.loss)
        self.assertFalse(torch.isnan(out_with_loss.loss))
        self.assertGreater(out_with_loss.loss.item(), 0.0)

        # Test backward pass
        out_with_loss.loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient in {name}")

    def test_generation_engine(self) -> None:
        model = VeyraLM(self.tiny_config)
        gen = GenerationEngine(model)

        prompt = [10, 20, 30]
        out_tokens = gen.generate(
            prompt,
            max_new_tokens=5,
            temperature=0.0,  # greedy deterministic
            stop_token_ids=[99],
        )
        self.assertEqual(len(out_tokens), len(prompt) + 5)
        self.assertEqual(out_tokens[:3], prompt)

        # Test stop token behavior (deterministic greedy)
        out_stopped = gen.generate(
            prompt,
            max_new_tokens=10,
            temperature=0.0,
            stop_token_ids=[out_tokens[3]],  # first generated token as stop token
        )
        self.assertEqual(len(out_stopped), len(prompt) + 1)

    def test_v4_qk_norm_gqa_sdpa_and_kv_cache(self) -> None:
        v4_cfg = ModelConfig(
            model_name="test-v4",
            vocab_size=128,
            context_length=32,
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            ffn_size=176,
            activation="swiglu",
            normalization="rmsnorm",
            tie_embeddings=True,
            qk_norm=True,
        )
        # Parameter count helper matches actual instantiated params (including QK-Norm weights).
        model = VeyraLM(v4_cfg)
        self.assertEqual(model.get_num_params(), v4_cfg.calculate_parameter_count()["total"])
        model.eval()

        # Verify strict causality with QK-Norm + GQA + SDPA.
        ids1 = torch.randint(0, v4_cfg.vocab_size, (1, 8))
        ids2 = ids1.clone()
        ids2[:, -1] = (ids2[:, -1] + 1) % v4_cfg.vocab_size
        with torch.no_grad():
            o1 = model(ids1).logits
            o2 = model(ids2).logits
        self.assertTrue(torch.allclose(o1[:, :-1, :], o2[:, :-1, :], atol=1e-5))
        self.assertFalse(torch.allclose(o1[:, -1, :], o2[:, -1, :]))

        # Verify KV-cache step-by-step decoding matches full forward logits.
        with torch.no_grad():
            full_logits = model(ids1).logits[:, -1, :]
            prefill = model(ids1[:, :-1], use_cache=True)
            step = model(ids1[:, -1:], past_key_values=prefill.past_key_values, use_cache=True)
        self.assertTrue(torch.allclose(full_logits, step.logits[:, -1, :], atol=1e-4))

    def test_z_loss_increases_loss_with_finite_grads(self) -> None:
        model = VeyraLM(self.tiny_config)
        input_ids = torch.randint(0, self.tiny_config.vocab_size, (2, 12))
        labels = torch.randint(0, self.tiny_config.vocab_size, (2, 12))
        labels[:, 0] = -100
        loss_plain = model(input_ids, labels=labels, z_loss_coef=0.0).loss
        loss_z = model(input_ids, labels=labels, z_loss_coef=1e-3).loss
        self.assertGreater(loss_z.item(), loss_plain.item())
        loss_z.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing grad for {name}")
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad in {name}")

    def test_track_a_plus_features_and_last_first_v_cleanup(self) -> None:
        cfg = ModelConfig(
            model_name="test-track-a-plus",
            vocab_size=128,
            context_length=16,
            hidden_size=64,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            ffn_size=128,
            activation="swiglu",
            normalization="rmsnorm",
            tie_embeddings=True,
            qk_norm=True,
            value_residual=True,
            attention_gating=True,
            unet_skip=True,
            mtp_num_heads=2,
            mtp_ffn_size=64,
            mtp_loss_coef=0.3,
            dynamic_ntk=True,
            dynamic_ntk_max_factor=2.0,
            mup=True,
            mup_base_width=32,
        )
        model = VeyraLM(cfg)
        self.assertEqual(model.get_num_params(), cfg.calculate_parameter_count()["total"])

        # Training pass: separated losses, finite grads, last_first_v cleared.
        model.train()
        ids = torch.randint(0, cfg.vocab_size, (2, 12))
        labels = torch.randint(0, cfg.vocab_size, (2, 12))
        out = model(ids, labels=labels, z_loss_coef=1e-4)
        self.assertIsNotNone(out.main_loss)
        self.assertIsNotNone(out.mtp_loss)
        self.assertGreater(out.loss.item(), out.main_loss.item())
        self.assertIsNone(model.layers[0].self_attn.last_first_v)
        out.loss.backward()
        self.assertIsNone(model.layers[0].self_attn.last_first_v)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad))

        # Eval pass past context_length (dynamic NTK): KV-cache step matches full forward.
        model.eval()
        long_ids = torch.randint(0, cfg.vocab_size, (1, 20))
        with torch.no_grad():
            full = model(long_ids).logits[:, -1, :]
            self.assertIsNone(model.layers[0].self_attn.last_first_v)
            pre = model(long_ids[:, :-1], use_cache=True)
            step = model(long_ids[:, -1:], past_key_values=pre.past_key_values, use_cache=True)
            self.assertIsNone(model.layers[0].self_attn.last_first_v)
        self.assertTrue(torch.allclose(full, step.logits[:, -1, :], atol=1e-4))

    def test_moe_fixed_capacity_all_experts_in_graph(self) -> None:
        cfg = ModelConfig(
            model_name="test-moe",
            vocab_size=64,
            context_length=16,
            hidden_size=32,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            ffn_size=64,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_ffn_size=32,
            moe_aux_loss_coef=0.01,
            tie_embeddings=True,
        )
        model = VeyraLM(cfg)
        self.assertEqual(model.get_num_params(), cfg.calculate_parameter_count()["total"])
        model.train()
        ids = torch.randint(0, cfg.vocab_size, (1, 6))
        labels = torch.randint(0, cfg.vocab_size, (1, 6))
        out = model(ids, labels=labels)
        self.assertIsNotNone(out.moe_aux_loss)
        out.loss.backward()
        # Every expert parameter must participate in autograd (prevents DDP unused-param crash).
        for layer in model.layers:
            for expert in layer.mlp.experts:
                for p in expert.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == "__main__":
    unittest.main()
