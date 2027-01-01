import shutil
import tempfile
import unittest
from pathlib import Path

from veyra.config.dataset_config import DatasetMixConfig, DatasetSourceConfig
from veyra.data.cleaner import TextCleaner
from veyra.data.pipeline import DatasetPipeline, ShardedTokenDataset
from veyra.tokenizer.bpe import VeyraTokenizer


class TestDatasetPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.tokenizer = VeyraTokenizer(vocab_size=300)
        self.tokenizer.train_from_texts([
            "Hello VEYRA",
            "This is a test corpus for dataset pipeline testing.",
            "Algorithms and systems programming in Python.",
        ])

    def tearDown(self) -> None:
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_text_cleaner_filtering_and_dedup(self) -> None:
        cleaner = TextCleaner(min_chars=15, max_chars=100)

        # Too short
        cleaned, reason = cleaner.clean_document("Short")
        self.assertIsNone(cleaned)
        self.assertEqual(reason, "too_short")

        # Repetitive
        repetitive = "a" * 30
        cleaned, reason = cleaner.clean_document(repetitive)
        self.assertIsNone(cleaned)
        self.assertEqual(reason, "repetitive")

        # Normal valid document
        valid_text = "This is a clean and valid document for training testing."
        cleaned, reason = cleaner.clean_document(valid_text)
        self.assertIsNotNone(cleaned)
        self.assertIsNone(reason)

        # Duplicate document
        cleaned_dup, reason_dup = cleaner.clean_document(valid_text)
        self.assertIsNone(cleaned_dup)
        self.assertEqual(reason_dup, "duplicate")

    def test_pipeline_sharding_and_loading(self) -> None:
        raw_file = self.temp_dir / "sample.txt"
        with open(raw_file, "w", encoding="utf-8") as f:
            f.write(
                "Document number one with sufficient length to pass the minimum character filter.\n\n"
                "Document number two discussing machine learning and neural network training loops.\n\n"
                "Document number three about operating systems and data structures in software.\n\n"
                "Document number four detailing the implementation of Transformer attention layers."
            )

        source = DatasetSourceConfig(
            name="test_sample",
            source_type="local",
            path_or_identifier=str(raw_file),
            file_format="txt",
            min_chars=10,
        )

        mix_cfg = DatasetMixConfig(
            max_sequence_length=16,
            train_ratio=0.75,
            val_ratio=0.25,
            sources=[source],
        )

        pipeline = DatasetPipeline(self.tokenizer)
        stats = pipeline.process_and_shard(mix_cfg, self.temp_dir / "shards")

        self.assertGreater(stats["total_documents"], 0)
        self.assertGreater(stats["total_tokens"], 0)

        # Test ShardedTokenDataset loading
        train_shards = list((self.temp_dir / "shards" / "train").glob("*.pt"))
        self.assertGreater(len(train_shards), 0)

        dataset = ShardedTokenDataset(train_shards, seq_length=16)
        self.assertGreater(len(dataset), 0)

        item = dataset[0]
        self.assertIn("input_ids", item)
        self.assertIn("labels", item)
        self.assertEqual(len(item["input_ids"]), 16)
        self.assertEqual(len(item["labels"]), 16)

    def test_pipeline_clears_stale_shards(self) -> None:
        raw_file = self.temp_dir / "sample.txt"
        raw_file.write_text(
            "One clean document long enough for the sharding pipeline to tokenize properly.",
            encoding="utf-8",
        )
        shards_dir = self.temp_dir / "shards"
        stale_val = shards_dir / "val" / "shard_00099.pt"
        stale_val.parent.mkdir(parents=True, exist_ok=True)
        stale_val.write_bytes(b"stale")
        mix_cfg = DatasetMixConfig(
            max_sequence_length=16,
            train_ratio=1.0,
            val_ratio=0.0,
            test_ratio=0.0,
            sources=[
                DatasetSourceConfig(
                    name="test_only",
                    source_type="local",
                    path_or_identifier=str(raw_file),
                    file_format="txt",
                    min_chars=10,
                )
            ],
        )
        DatasetPipeline(self.tokenizer).process_and_shard(mix_cfg, shards_dir)
        self.assertFalse(stale_val.exists())

    def test_shard_slices_do_not_serialize_full_storage(self) -> None:
        import torch

        raw_file = self.temp_dir / "many_docs.txt"
        docs = [
            f"Document {i} explains transformers, tokenization, attention mechanisms, and optimization."
            for i in range(40)
        ]
        raw_file.write_text("\n\n".join(docs), encoding="utf-8")
        shards_dir = self.temp_dir / "shards_sliced"
        mix_cfg = DatasetMixConfig(
            max_sequence_length=16,
            train_ratio=0.8,
            val_ratio=0.2,
            test_ratio=0.0,
            sources=[
                DatasetSourceConfig(
                    name="many",
                    source_type="local",
                    path_or_identifier=str(raw_file),
                    file_format="txt",
                    min_chars=10,
                )
            ],
        )
        stats = DatasetPipeline(self.tokenizer).process_and_shard(mix_cfg, shards_dir, shard_size=2)
        self.assertGreater(stats["num_train_shards"], 2)
        for shard_file in (shards_dir / "train").glob("*.pt"):
            t = torch.load(shard_file, weights_only=True)
            self.assertEqual(t.dtype, torch.int32)
            self.assertEqual(t.untyped_storage().nbytes(), t.numel() * t.element_size())

        ds = ShardedTokenDataset(list((shards_dir / "train").glob("*.pt")), seq_length=16)
        sample = ds[0]
        self.assertEqual(sample["input_ids"].dtype, torch.long)
        self.assertEqual(sample["labels"].dtype, torch.long)

    def test_smollm2_mix_and_smoltalk_registered(self) -> None:
        from veyra.data.hf_streamer import PRETRAINING_RECIPES
        from veyra.data.instruction import INSTRUCTION_DATASETS, InstructionDataset

        self.assertIn("fineweb_edu_dedup", PRETRAINING_RECIPES)
        self.assertIn("cosmopedia_v2", PRETRAINING_RECIPES)
        self.assertIn("codeparrot_clean", PRETRAINING_RECIPES)
        self.assertIn("smoltalk", INSTRUCTION_DATASETS)
        self.assertIn("tested_python_alpaca", INSTRUCTION_DATASETS)

        ds = InstructionDataset(
            [{"prompt": "Hi", "response": "Hello there friend!"}],
            tokenizer=self.tokenizer,
            max_length=12,
        )
        stats = ds.stats
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["truncated"], 1)
        self.assertGreater(stats["assistant_token_ratio"], 0.0)

        # Multi-turn dialog whose total tokens exceed max_length even though
        # assistant target count alone is < max_length must still be hard-capped.
        multi_turn = {
            "messages": [
                {"role": "user", "content": "word " * 10},
                {"role": "assistant", "content": "ans1"},
                {"role": "user", "content": "filler " * 40},
                {"role": "assistant", "content": "ans2"},
            ]
        }
        mt_ds = InstructionDataset([multi_turn], tokenizer=self.tokenizer, max_length=24)
        self.assertEqual(len(mt_ds), 1)
        item = mt_ds[0]
        self.assertEqual(item["input_ids"].shape[0], 23)
        self.assertEqual(item["labels"].shape[0], 23)


if __name__ == "__main__":
    unittest.main()
