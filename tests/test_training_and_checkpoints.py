import shutil
import tempfile
import unittest
from pathlib import Path
import torch

from veyra.checkpoints.manager import CheckpointManager
from veyra.config.model_config import ModelConfig
from veyra.config.training_config import TrainingConfig
from veyra.data.pipeline import ShardedTokenDataset
from veyra.evaluation.evaluator import ModelEvaluator
from veyra.model.model import VeyraLM
from veyra.tokenizer.bpe import VeyraTokenizer
from veyra.training.trainer import Trainer


class TestTrainingAndCheckpoints(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config = ModelConfig(
            model_name="test-micro",
            vocab_size=64,
            context_length=16,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            num_kv_heads=2,
            ffn_size=88,
            tie_embeddings=True,
        )
        self.model = VeyraLM(self.config)

    def tearDown(self) -> None:
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_checkpoint_save_and_load(self) -> None:
        mgr = CheckpointManager(self.temp_dir / "ckpts")
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        save_path = mgr.save_checkpoint(
            model=self.model,
            optimizer=opt,
            step=42,
            loss=2.345,
            model_config=self.config,
            tag="test_step.pt",
        )
        self.assertTrue(save_path.exists())

        # Inspect checkpoint
        info = mgr.inspect_checkpoint(save_path)
        self.assertEqual(info["step"], 42)
        self.assertAlmostEqual(info["loss"], 2.345, places=3)

        # Load checkpoint
        loaded_model, payload = mgr.load_checkpoint(save_path)
        self.assertEqual(payload["step"], 42)
        # Compare weights
        for p1, p2 in zip(self.model.parameters(), loaded_model.parameters()):
            self.assertTrue(torch.equal(p1, p2))

        # List checkpoints
        ckpts = mgr.list_checkpoints()
        self.assertEqual(len(ckpts), 1)

    def test_micro_training_and_eval(self) -> None:
        # Create synthetic shard
        shard_path = self.temp_dir / "shard.pt"
        # 16 sequences of length 17 (16 tokens + 1 target offset)
        dummy_tokens = torch.randint(0, self.config.vocab_size, (16, 17))
        torch.save(dummy_tokens, shard_path)

        dataset = ShardedTokenDataset([shard_path], seq_length=16)

        train_cfg = TrainingConfig(
            run_name="test-run",
            output_dir=str(self.temp_dir / "ckpts"),
            device="cpu",
            batch_size=4,
            gradient_accumulation_steps=1,
            max_steps=5,
            eval_interval=5,
            save_interval=5,
            log_interval=1,
            learning_rate=1e-3,
            warmup_steps=1,
        )

        trainer = Trainer(
            model=self.model,
            training_config=train_cfg,
            train_dataset=dataset,
            val_dataset=dataset,
        )

        results = trainer.train()
        self.assertEqual(results["final_step"], 5)
        self.assertTrue(Path(results["latest_checkpoint"]).exists())

        # Evaluation
        tok = VeyraTokenizer(vocab_size=64)
        evaluator = ModelEvaluator(self.model, tok, device="cpu")
        eval_metrics = evaluator.evaluate_loss_and_perplexity(dataset, batch_size=4)
        self.assertIn("loss", eval_metrics)
        self.assertIn("perplexity", eval_metrics)

    def test_best_pt_compact_and_max_to_keep_one_uses_latest(self) -> None:
        shard_path = self.temp_dir / "shard.pt"
        torch.save(torch.randint(0, self.config.vocab_size, (16, 17)), shard_path)
        dataset = ShardedTokenDataset([shard_path], seq_length=16)

        ckpt_dir = self.temp_dir / "ckpts_compact"
        train_cfg = TrainingConfig(
            run_name="test-compact",
            output_dir=str(ckpt_dir),
            device="cpu",
            precision="bfloat16",
            batch_size=4,
            gradient_accumulation_steps=1,
            max_steps=4,
            eval_interval=2,
            save_interval=2,
            log_interval=2,
            max_to_keep=1,
            learning_rate=1e-3,
            warmup_steps=1,
        )
        trainer = Trainer(self.model, train_cfg, dataset, dataset)
        trainer.train()

        best_pt = ckpt_dir / "best.pt"
        latest_pt = ckpt_dir / "latest.pt"
        self.assertTrue(best_pt.exists())
        self.assertTrue(latest_pt.exists())
        # max_to_keep=1 writes directly to latest.pt instead of accumulating step_*.pt.
        self.assertEqual(list(ckpt_dir.glob("step_*.pt")), [])
        # best.pt is compact weights-only (no optimizer state) and smaller than latest.pt.
        best_payload = CheckpointManager._load_payload(best_pt, map_location="cpu")
        latest_payload = CheckpointManager._load_payload(latest_pt, map_location="cpu")
        self.assertIsNone(best_payload["optimizer_state_dict"])
        self.assertIsNotNone(latest_payload["optimizer_state_dict"])
        self.assertLess(best_pt.stat().st_size, latest_pt.stat().st_size)

        # Resume from compact bfloat16 best.pt into fp32 Trainer works seamlessly.
        resumed_trainer = Trainer(VeyraLM(self.config), train_cfg, dataset, dataset)
        resumed_trainer.resume_from_checkpoint(best_pt)
        self.assertEqual(next(resumed_trainer.model.parameters()).dtype, torch.float32)

    def test_failed_save_cleans_up_tmp_file_and_reports_disk(self) -> None:
        from unittest.mock import patch

        mgr = CheckpointManager(self.temp_dir / "ckpts_fail")
        with patch("veyra.checkpoints.manager.torch.save", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(RuntimeError) as ctx:
                mgr.save_checkpoint(
                    model=self.model,
                    optimizer=None,
                    step=1,
                    loss=1.0,
                    model_config=self.config,
                    tag="best.pt",
                )
        self.assertIn("disk[", str(ctx.exception))
        self.assertEqual(list((self.temp_dir / "ckpts_fail").glob(".tmp_*.pt")), [])

    def test_wsd_schedule_and_z_loss_training(self) -> None:
        shard_path = self.temp_dir / "shard_wsd.pt"
        torch.save(torch.randint(0, self.config.vocab_size, (16, 17), dtype=torch.int32), shard_path)
        dataset = ShardedTokenDataset([shard_path], seq_length=16)

        train_cfg = TrainingConfig(
            run_name="test-wsd",
            output_dir=str(self.temp_dir / "ckpts_wsd"),
            device="cpu",
            batch_size=4,
            gradient_accumulation_steps=1,
            max_steps=100,
            warmup_steps=10,
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            lr_schedule="wsd",
            wsd_decay_ratio=0.2,
            z_loss_coef=1e-4,
            eval_interval=0,
            save_interval=0,
            log_interval=50,
        )
        trainer = Trainer(self.model, train_cfg, dataset)
        # Warmup -> stable peak plateau (steps 10..79) -> cosine decay (steps 80..100)
        self.assertAlmostEqual(trainer.get_lr(0), 1e-4, places=7)
        self.assertAlmostEqual(trainer.get_lr(9), 1e-3, places=7)
        self.assertAlmostEqual(trainer.get_lr(40), 1e-3, places=7)
        self.assertAlmostEqual(trainer.get_lr(79), 1e-3, places=7)
        self.assertLess(trainer.get_lr(90), 1e-3)
        self.assertGreater(trainer.get_lr(90), 1e-4)
        self.assertAlmostEqual(trainer.get_lr(100), 1e-4, places=7)

        # Short run confirms int32 shard -> long input_ids + z_loss training works cleanly.
        train_cfg.max_steps = 3
        train_cfg.warmup_steps = 1
        trainer_short = Trainer(VeyraLM(self.config), train_cfg, dataset)
        res = trainer_short.train()
        self.assertEqual(res["final_step"], 3)

    def test_ema_mup_gns_and_fp32_latest_checkpoint(self) -> None:
        cfg = ModelConfig(
            model_name="test-track-a-train",
            vocab_size=64,
            context_length=16,
            hidden_size=32,
            num_layers=2,
            num_heads=2,
            num_kv_heads=2,
            ffn_size=64,
            tie_embeddings=True,
            mup=True,
            mup_base_width=16,
            mtp_num_heads=1,
            mtp_ffn_size=32,
        )
        shard_path = self.temp_dir / "shard_ema.pt"
        torch.save(torch.randint(0, cfg.vocab_size, (16, 17), dtype=torch.int32), shard_path)
        dataset = ShardedTokenDataset([shard_path], seq_length=16)

        ckpt_dir = self.temp_dir / "ckpts_ema"
        train_cfg = TrainingConfig(
            run_name="test-ema-gns",
            output_dir=str(ckpt_dir),
            device="cpu",
            precision="bfloat16",
            batch_size=4,
            gradient_accumulation_steps=2,
            max_steps=4,
            warmup_steps=1,
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            eval_interval=2,
            save_interval=2,
            log_interval=2,
            max_to_keep=1,
            use_ema=True,
            ema_decay=0.9,
            gradient_noise_scale=True,
            gradient_noise_interval=1,
            gradient_noise_probe_elements=10_000,
        )
        model = VeyraLM(cfg)
        trainer = Trainer(model, train_cfg, dataset, dataset)
        # muP scales hidden 2D matrices down by base_width / hidden_size or up by hidden_size / base_width.
        mults = {g.get("lr_mult") for g in trainer.optimizer.param_groups}
        self.assertGreater(len(mults), 1)
        res = trainer.train()
        self.assertEqual(res["final_step"], 4)
        self.assertIsNotNone(trainer.last_grad_noise_scale_tokens)

        # latest.pt preserves fp32 master weights even when training precision is bfloat16.
        latest_payload = CheckpointManager._load_payload(ckpt_dir / "latest.pt", map_location="cpu")
        self.assertEqual(latest_payload["model_state_dict"]["tok_embeddings.weight"].dtype, torch.float32)
        self.assertIn("ema_state_dict", latest_payload)

        # Clean inference export strips MTP training blocks.
        export_model, _ = CheckpointManager.load_checkpoint(ckpt_dir / "model.pt", device="cpu")
        self.assertEqual(export_model.config.mtp_num_heads, 0)
        self.assertEqual(len(export_model.mtp_blocks), 0)


if __name__ == "__main__":
    unittest.main()
