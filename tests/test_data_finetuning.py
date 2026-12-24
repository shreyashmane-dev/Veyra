from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

from veyra.config.validation import ConfigValidator
from veyra.data.dataset_pipeline import (
    DatasetAuditor,
    DatasetCleaner,
    DatasetDeduplicator,
    DatasetFormatter,
    DatasetLoader,
    DatasetSplitter,
    DatasetValidator,
    TokenLengthAnalyzer,
)
from veyra.finetuning.adapters import AdapterError, AdapterManager, AdapterMetadata
from veyra.finetuning.config import LoRAConfig
from veyra.finetuning.trainer import (
    HardwareRequirementError,
    TrainingDependenciesMissing,
    TrainingManager,
)


class TestDatasetPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_loader_formats_and_formatter(self) -> None:
        jsonl = self.tmp / "data.jsonl"
        jsonl.write_text(
            "\n".join(
                [
                    json.dumps({"instruction": "Say hi", "input": "", "output": "hi", "id": "1"}),
                    json.dumps({"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello"}], "id": "2"}),
                    "not json",
                ]
            ),
            encoding="utf-8",
        )
        records = DatasetLoader.load(jsonl)
        self.assertEqual(len(records), 3)
        formatted = DatasetFormatter.format_records(records)
        self.assertEqual(formatted[0]["messages"][1]["content"], "hi")
        self.assertEqual(formatted[1]["messages"][0]["role"], "user")
        self.assertTrue(formatted[2]["_malformed"])

        csv_path = self.tmp / "data.csv"
        csv_path.write_text("text\nhello world\nsecond row\n", encoding="utf-8")
        self.assertEqual(len(DatasetLoader.load(csv_path)), 2)
        json_path = self.tmp / "data.json"
        json_path.write_text(json.dumps({"data": [{"question": "Q?", "answer": "A!"}]}), encoding="utf-8")
        loaded = DatasetLoader.load(json_path)
        self.assertEqual(DatasetFormatter.format_record(loaded[0])["messages"][0]["content"], "Q?")
        txt_path = self.tmp / "data.txt"
        txt_path.write_text("first paragraph\n\nsecond paragraph", encoding="utf-8")
        self.assertEqual(len(DatasetLoader.load(txt_path)), 2)

    def test_validator_cleaner_dedup_splitter_analyzer(self) -> None:
        validator = DatasetValidator()
        self.assertEqual(validator.validate_record(0, {"messages": [{"role": "user", "content": "hi"}]})[0].field, "messages")
        self.assertEqual(validator.validate_record(0, {"text": "   "})[0].field, "text")
        self.assertEqual(validator.validate_record(0, {})[0].field, "record")
        self.assertEqual(validator.validate_record(0, {"text": "ok"}), [])

        cleaner = DatasetCleaner(scrub_pii=True)
        cleaned = cleaner.clean_record({"messages": [{"role": "user", "content": "  email a@b.com  "}]})
        self.assertEqual(cleaned["messages"][0]["content"], "email [EMAIL]")

        records = [
            {"text": "same text value", "id": "a"},
            {"text": "same   TEXT value", "id": "b"},
            {"text": "different content here", "id": "c"},
        ]
        unique, stats = DatasetDeduplicator().deduplicate(records)
        self.assertEqual(len(unique), 2)
        self.assertEqual(stats["exact_duplicates"], 1)
        near, near_stats = DatasetDeduplicator().deduplicate(
            [{"text": "the quick brown fox jumps over"}, {"text": "the quick brown fox leaps over"}],
            near_duplicate=True,
            jaccard_threshold=0.3,
        )
        self.assertGreaterEqual(near_stats["near_duplicates"], 1)

        grouped = [
            {"text": f"shared group {i}", "group_id": "g1" if i < 2 else "g2"}
            for i in range(4)
        ]
        split = DatasetSplitter(seed=7).split(grouped, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
        seen: set[str] = set()
        for name in ("train", "val", "test"):
            keys = {r["group_id"] for r in split[name]}
            self.assertFalse(seen & keys, f"group leaked into {name}")
            seen |= keys
        self.assertEqual(sum(len(v) for v in split.values()), 4)
        with self.assertRaises(ValueError):
            DatasetSplitter().split(records, ratios=(-1, 1, 1))

        stats = TokenLengthAnalyzer().analyze([{"text": "one two three"}, {"text": "four"}], context_length=2)
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["max"], 3)
        self.assertEqual(stats["over_context_length"], 1)

    def test_auditor_writes_splits_and_manifest(self) -> None:
        source = self.tmp / "raw.jsonl"
        rows = []
        for i in range(10):
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": f"Question {i} about topic {i}"},
                        {"role": "assistant", "content": f"Answer {i} for topic {i}"},
                    ],
                    "id": f"t{i}",
                    "group_id": f"g{i}",
                }
            )
        rows.append(dict(rows[0]))  # exact duplicate
        rows.append({"messages": [{"role": "user", "content": "no answer"}]})  # invalid
        source.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        report = DatasetAuditor(seed=3).run(
            source,
            self.tmp / "out",
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
        )
        self.assertEqual(report["counts"]["input"], 12)
        self.assertEqual(report["counts"]["invalid"], 1)
        self.assertEqual(report["counts"]["after_dedup"], 10)
        self.assertIsNone(report["validation_loss"])
        self.assertEqual(
            sum(report["counts"][f"{split}_records"] for split in ("train", "val", "test")), 10
        )
        for split in ("train", "val", "test"):
            self.assertTrue(Path(report["files"][split]).exists())
        manifest = json.loads((self.tmp / "out" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["seed"], 3)


class TestFinetuning(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lora_config_defaults_and_validation(self) -> None:
        config = LoRAConfig()
        self.assertEqual((config.rank, config.alpha), (16, 32))
        self.assertEqual(config.method, "qlora")
        self.assertTrue(config.load_in_4bit)
        with self.assertRaises(ValueError):
            LoRAConfig(method="bad")
        with self.assertRaises(ValueError):
            LoRAConfig(method="qlora", load_in_4bit=False)
        with self.assertRaises(ValueError):
            LoRAConfig(dataset_path="data/processed/sft/test.jsonl")
        with self.assertRaises(ValueError):
            LoRAConfig(eval_dataset_path="data/processed/sft/test.jsonl")
        with self.assertRaises(ValueError):
            LoRAConfig.from_dict({"rank": 16, "unknown_key": 1})
        with self.assertRaises(ValueError):
            LoRAConfig(rank=0)

        temp_cfg = self.tmp / "qlora.yaml"
        temp_cfg.write_text(
            "adapter_name: test-adapter\nmethod: lora\nload_in_4bit: false\nrank: 8\nalpha: 16\n",
            encoding="utf-8",
        )
        loaded = LoRAConfig.from_yaml(temp_cfg)
        self.assertEqual(loaded.adapter_name, "test-adapter")
        self.assertEqual(loaded.rank, 8)

    def test_adapter_manager_discovery_export(self) -> None:
        root = self.tmp / "adapters"
        adapter = root / "demo"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "Qwen/test", "r": 16, "lora_alpha": 32, "target_modules": ["q_proj"]}),
            encoding="utf-8",
        )
        (adapter / "adapter_model.safetensors").write_bytes(b"fake-weights")
        manager = AdapterManager(root)
        manager.write_metadata(
            adapter,
            AdapterMetadata(id="demo", name="Demo", base_model="Qwen/test", rank=16, alpha=32),
        )
        listed = manager.list_adapters()
        self.assertEqual(len(listed), 1)
        record = manager.load("demo")
        self.assertEqual(manager.active_adapter, "demo")
        self.assertEqual(record["metadata"]["rank"], 16)
        with self.assertRaises(AdapterError):
            manager.resolve_path("../escape")
        with self.assertRaises(AdapterError):
            manager.inspect("missing")

        zipped = manager.export("demo", self.tmp / "exports" / "demo", fmt="zip")
        self.assertTrue(zipped.exists() and zipped.suffix == ".zip")
        with zipfile.ZipFile(zipped) as archive:
            names = archive.namelist()
        self.assertTrue(any(name.endswith("adapter_config.json") for name in names))
        dir_export = manager.export("demo", self.tmp / "exports" / "demo-dir", fmt="dir")
        self.assertTrue((dir_export / "adapter_config.json").exists())
        with self.assertRaises(AdapterError):
            manager.export("demo", dir_export, fmt="dir")
        with self.assertRaises(AdapterError):
            manager.export("demo", self.tmp / "x", fmt="invalid")

        bad = root / "broken"
        bad.mkdir()
        (bad / "adapter_config.json").write_text("{}", encoding="utf-8")
        items = {item["id"]: item for item in manager.list_adapters()}
        self.assertIn("error", items["broken"])

    def test_training_manager_dry_run_and_guards(self) -> None:
        manager = TrainingManager(self.tmp / "adapters")
        config = LoRAConfig(dataset_path=str(self.tmp / "missing.jsonl"))
        plan = manager.train(config, dry_run=True)
        self.assertEqual(plan["method"], "qlora")
        self.assertEqual((plan["rank"], plan["alpha"]), (16, 32))
        self.assertFalse(plan["dataset_exists"])
        self.assertIn("Dry run", plan["note"])
        self.assertIn("required_packages_missing", plan)
        self.assertTrue(plan["can_train_here"] == (plan["gpu_ready"] and not plan["required_packages_missing"]))

        env = TrainingManager.environment_report()
        self.assertIn("torch", env.dependencies)
        with self.assertRaises(TrainingDependenciesMissing):
            manager.check_requirements(config)

        test_file = self.tmp / "test.jsonl"
        test_file.write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            TrainingManager._validate_dataset(test_file)

        bad_file = self.tmp / "bad.jsonl"
        bad_file.write_text(json.dumps({"messages": [{"role": "user", "content": "x"}]}) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            TrainingManager._validate_dataset(bad_file)

        good_file = self.tmp / "good.jsonl"
        good_file.write_text(
            json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}) + "\n",
            encoding="utf-8",
        )
        records, report = TrainingManager._validate_dataset(good_file)
        self.assertEqual(len(records), 1)
        self.assertEqual(report["invalid"], 0)


class TestConfigValidation(unittest.TestCase):
    def test_repository_configs_validate(self) -> None:
        report = ConfigValidator().validate_paths()
        self.assertTrue(report["valid"], report)
        self.assertGreaterEqual(report["checked"], 10)

    def test_invalid_config_reports_errors(self) -> None:
        import tempfile

        tmp = Path(tempfile.mkdtemp())
        try:
            bad = tmp / "bad_lora.yaml"
            bad.write_text("rank: 0\nalpha: 32\nmethod: qlora\nload_in_4bit: false\n", encoding="utf-8")
            report = ConfigValidator().validate_file(bad)
            self.assertFalse(report["valid"])
            self.assertTrue(report["errors"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
