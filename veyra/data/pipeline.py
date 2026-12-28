from __future__ import annotations

from array import array
import csv
import json
from pathlib import Path
import random
from typing import Any, Iterator
import torch
from torch.utils.data import Dataset

from ..config.dataset_config import DatasetMixConfig, DatasetSourceConfig
from ..tokenizer.bpe import VeyraTokenizer
from .cleaner import TextCleaner


class ShardedTokenDataset(Dataset):
    """PyTorch Dataset that loads tokenized shards for training."""

    def __init__(self, shard_paths: list[Path], seq_length: int) -> None:
        self.seq_length = seq_length
        self.samples: list[torch.Tensor] = []
        for p in shard_paths:
            data = torch.load(p, weights_only=True)
            if isinstance(data, torch.Tensor):
                for seq in data:
                    self.samples.append(seq)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        seq = self.samples[idx].long()
        input_ids = seq[:-1]
        labels = seq[1:]
        return {"input_ids": input_ids, "labels": labels}


class DatasetPipeline:
    """End-to-end dataset preprocessing, tokenization, sharding, and mixing pipeline."""

    def __init__(self, tokenizer: VeyraTokenizer, seed: int = 42) -> None:
        self.tokenizer = tokenizer
        self.seed = seed

    def load_raw_source(self, source_cfg: DatasetSourceConfig) -> list[str]:
        """Loads raw text from a local file path."""
        p = Path(source_cfg.path_or_identifier)
        if not p.exists():
            raise FileNotFoundError(f"Dataset source file not found: {p}")

        docs: list[str] = []
        fmt = source_cfg.file_format.lower()
        if fmt == "txt":
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            raw_docs = [d.strip() for d in content.replace("\r\n", "\n").split("\n\n") if d.strip()]
            docs.extend(raw_docs if raw_docs else ([content] if content.strip() else []))
        elif fmt in {"jsonl", "ndjson"}:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL in {p} line {line_no}: {exc}") from exc
                    if isinstance(record, dict):
                        val = record.get(source_cfg.text_column, "")
                        if val:
                            docs.append(str(val))
        elif fmt == "json":
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = data.get("data", [data])
            if not isinstance(data, list):
                raise ValueError("JSON dataset must contain a list of records")
            for record in data:
                if isinstance(record, dict) and record.get(source_cfg.text_column):
                    docs.append(str(record[source_cfg.text_column]))
                elif isinstance(record, str):
                    docs.append(record)
        elif fmt == "csv":
            with open(p, "r", encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f):
                    val = row.get(source_cfg.text_column, "")
                    if val:
                        docs.append(str(val))
        else:
            raise ValueError(f"Unsupported file format: {fmt}")
        return docs

    def process_and_shard(
        self,
        mix_config: DatasetMixConfig,
        output_dir: str | Path,
        shard_size: int = 5000,
        include_private: bool = False,
    ) -> dict[str, Any]:
        """Processes configured sources, applies per-source filtering, and saves shards."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "train").mkdir(exist_ok=True)
        (out_path / "val").mkdir(exist_ok=True)
        (out_path / "metadata").mkdir(exist_ok=True)

        all_cleaned_docs: list[tuple[str, str]] = []
        source_summaries: list[dict[str, Any]] = []
        seen_global: set[str] = set()
        dedup_cleaner = TextCleaner(min_chars=1, max_chars=10_000_000, filter_duplicates=True)

        for source in mix_config.sources:
            if "private" in source.path_or_identifier.lower() and not include_private:
                continue
            if source.sampling_weight <= 0:
                source_summaries.append({
                    "source_name": source.name,
                    "license": source.license,
                    "sampling_weight": source.sampling_weight,
                    "skipped": "non-positive sampling_weight",
                })
                continue
            raw_docs = self.load_raw_source(source)
            cleaner = TextCleaner(
                min_chars=source.min_chars,
                max_chars=source.max_chars,
                filter_duplicates=source.filter_duplicates,
            )
            cleaned_docs, stats = cleaner.clean_corpus(raw_docs)
            kept_for_source = 0
            for doc in cleaned_docs:
                if source.filter_duplicates:
                    digest = dedup_cleaner.hash_text(doc)
                    if digest in seen_global:
                        continue
                    seen_global.add(digest)
                all_cleaned_docs.append((doc, source.name))
                kept_for_source += 1

            source_summaries.append({
                "source_name": source.name,
                "license": source.license,
                "path_or_identifier": source.path_or_identifier,
                "sampling_weight": source.sampling_weight,
                "min_chars": source.min_chars,
                "max_chars": source.max_chars,
                "total_raw": stats.total_docs,
                "kept": kept_for_source,
                "dropped_empty": stats.dropped_empty,
                "dropped_length": stats.dropped_length,
                "dropped_repetitive": stats.dropped_repetitive,
                "dropped_duplicate": stats.dropped_duplicate,
            })

        if not all_cleaned_docs:
            raise ValueError("No valid documents remained after preprocessing.")

        random.seed(self.seed)
        random.shuffle(all_cleaned_docs)

        chunk_len = mix_config.max_sequence_length + 1
        use_int32 = self.tokenizer.vocab_size < 2**31
        all_token_stream: array[int] | list[int] = array("i") if use_int32 else []
        for idx, (doc, _source_name) in enumerate(all_cleaned_docs, start=1):
            tokens = self.tokenizer.encode(doc, add_bos=True, add_eos=True)
            all_token_stream.extend(tokens)
            if len(all_cleaned_docs) >= 20000 and idx % 25000 == 0:
                print(f"    Tokenized {idx:,}/{len(all_cleaned_docs):,} docs ({len(all_token_stream):,} tokens)...", flush=True)

        total_tokens = len(all_token_stream)
        num_chunks = total_tokens // chunk_len
        if num_chunks == 0:
            pad_needed = chunk_len - total_tokens
            all_token_stream.extend([self.tokenizer.pad_token_id] * pad_needed)
            num_chunks = 1

        used_len = num_chunks * chunk_len
        if isinstance(all_token_stream, array):
            packed_tensors = (
                torch.frombuffer(memoryview(all_token_stream), dtype=torch.int32)[:used_len]
                .clone()
                .view(num_chunks, chunk_len)
            )
        else:
            packed_tensors = torch.tensor(all_token_stream[:used_len], dtype=torch.long).view(num_chunks, chunk_len)
        del all_token_stream

        # Deterministic document-level/packed split honoring all configured ratios.
        ratios = {
            "train": max(0.0, mix_config.train_ratio),
            "val": max(0.0, mix_config.val_ratio),
            "test": max(0.0, mix_config.test_ratio),
        }
        total_ratio = sum(ratios.values())
        if total_ratio <= 0:
            raise ValueError("train_ratio + val_ratio + test_ratio must be positive")
        counts = {k: int(num_chunks * v / total_ratio) for k, v in ratios.items()}
        active = [k for k, v in ratios.items() if v > 0]
        for k in active:
            if counts[k] == 0 and num_chunks >= len(active):
                donor = max(active, key=lambda key: counts[key])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[k] += 1
        counts["train"] += num_chunks - sum(counts.values())
        if counts["train"] == 0:
            # Never produce an empty training split from a non-empty corpus.
            donor = max(("val", "test"), key=lambda key: counts[key])
            if counts[donor] > 0:
                counts[donor] -= 1
                counts["train"] = 1

        train_chunks = packed_tensors[: counts["train"]]
        val_chunks = packed_tensors[counts["train"] : counts["train"] + counts["val"]]
        test_chunks = packed_tensors[counts["train"] + counts["val"] :]
        split_chunks = {"train": train_chunks, "val": val_chunks, "test": test_chunks}

        shard_files: dict[str, list[str]] = {}
        for split_name, tensor in split_chunks.items():
            split_dir = out_path / split_name
            split_dir.mkdir(exist_ok=True)
            for stale_shard in split_dir.glob("*.pt"):
                stale_shard.unlink(missing_ok=True)
            files: list[str] = []
            for i in range(0, len(tensor), shard_size):
                shard_file = split_dir / f"shard_{i // shard_size:05d}.pt"
                # Clone slice so torch.save writes only this shard instead of the full packed_tensors storage.
                torch.save(tensor[i : i + shard_size].clone().contiguous(), shard_file)
                files.append(str(shard_file))
            shard_files[split_name] = files

        stats_meta = {
            "version": mix_config.version,
            "seed": self.seed,
            "total_documents": len(all_cleaned_docs),
            "total_tokens": total_tokens,
            "sequence_length": mix_config.max_sequence_length,
            "train_sequences": int(counts["train"]),
            "val_sequences": int(counts["val"]),
            "test_sequences": int(counts["test"]),
            "num_train_shards": len(shard_files["train"]),
            "num_val_shards": len(shard_files["val"]),
            "num_test_shards": len(shard_files["test"]),
            "test_evaluated": False,
            "sources": source_summaries,
        }
        with open(out_path / "metadata" / "stats.json", "w", encoding="utf-8") as f:
            json.dump(stats_meta, f, indent=2)
        return stats_meta
