from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable

from .cleaner import TextCleaner

VALID_ROLES = {"system", "user", "assistant", "tool"}
ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
}


@dataclass
class ValidationIssue:
    index: int
    field: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "field": self.field, "message": self.message}


class DatasetLoader:
    """Loads local JSONL/JSON/CSV/TXT files and optional Hugging Face datasets."""

    @staticmethod
    def load(
        source: str | Path,
        file_format: str | None = None,
        text_column: str = "text",
        max_samples: int | None = None,
        hf_split: str = "train",
        hf_config: str | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(source, str) and source.startswith(("hf://", "hf:")):
            identifier = source.split("://", 1)[-1] if source.startswith("hf://") else source[3:]
            return DatasetLoader.load_huggingface(identifier, split=hf_split, config=hf_config, max_samples=max_samples)

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset source not found: {path}")
        fmt = (file_format or path.suffix.lstrip(".")).lower()
        records: list[dict[str, Any]] = []
        if fmt in {"jsonl", "ndjson"}:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        records.append({"_malformed": True, "_line": line_no, "_error": str(exc), "text": line})
                        continue
                    if isinstance(obj, dict):
                        obj.setdefault("_source", str(path))
                        records.append(obj)
                    else:
                        records.append({"text": str(obj), "_source": str(path)})
                    if max_samples and len(records) >= max_samples:
                        break
        elif fmt == "json":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            if isinstance(data, dict):
                # Accept {"data": [...]} or single record.
                data = data.get("data", data.get("records", [data])) if any(k in data for k in ("data", "records")) else [data]
            if not isinstance(data, list):
                raise ValueError("JSON dataset must be a list or an object containing a list")
            for obj in data:
                if isinstance(obj, dict):
                    obj.setdefault("_source", str(path))
                    records.append(obj)
                else:
                    records.append({"text": str(obj), "_source": str(path)})
                if max_samples and len(records) >= max_samples:
                    break
        elif fmt in {"txt", "md", "text"}:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            docs = [d.strip() for d in re.split(r"\n\s*\n", content) if d.strip()] or ([content.strip()] if content.strip() else [])
            for doc in docs:
                records.append({"text": doc, "_source": str(path)})
                if max_samples and len(records) >= max_samples:
                    break
        elif fmt == "csv":
            with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                for row in csv.DictReader(f):
                    row["_source"] = str(path)
                    records.append(dict(row))
                    if max_samples and len(records) >= max_samples:
                        break
        else:
            raise ValueError(f"Unsupported dataset format: {fmt}")
        if text_column != "text" and fmt in {"txt", "md", "text"}:
            pass
        return records

    @staticmethod
    def load_huggingface(
        identifier: str,
        split: str = "train",
        config: str | None = None,
        max_samples: int | None = None,
        streaming: bool = True,
    ) -> list[dict[str, Any]]:
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Loading Hugging Face datasets requires optional dependency 'datasets'. "
                "Install with: pip install -e '.[data]'"
            ) from exc
        kwargs: dict[str, Any] = {"split": split, "streaming": streaming}
        if config:
            kwargs["name"] = config
        dataset = load_dataset(identifier, **kwargs)
        records: list[dict[str, Any]] = []
        for item in dataset:
            record = dict(item)
            record["_source"] = f"hf:{identifier}:{split}"
            records.append(record)
            if max_samples and len(records) >= max_samples:
                break
        return records


class DatasetFormatter:
    """Converts heterogeneous conversation schemas into canonical messages records."""

    @staticmethod
    def _role(role: Any) -> str | None:
        return ROLE_MAP.get(str(role or "").strip().lower())

    @classmethod
    def format_record(cls, record: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(record, dict):
            return None
        if record.get("_malformed"):
            return {"_malformed": True, "_line": record.get("_line"), "_error": record.get("_error")}
        provenance = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
        provenance = {
            **provenance,
            "source": provenance.get("source") or record.get("_source") or record.get("source") or "unknown",
        }
        if record.get("license"):
            provenance["license"] = record["license"]
        out: dict[str, Any]
        if isinstance(record.get("messages"), list):
            messages = []
            for raw in record["messages"]:
                if not isinstance(raw, dict):
                    continue
                role = cls._role(raw.get("role"))
                if role:
                    messages.append({"role": role, "content": str(raw.get("content", "")).strip()})
            out = {"messages": messages}
        elif isinstance(record.get("conversations"), list):
            messages = []
            for raw in record["conversations"]:
                if not isinstance(raw, dict):
                    continue
                role = cls._role(raw.get("from", raw.get("role")))
                if role:
                    content = raw.get("value", raw.get("content", ""))
                    messages.append({"role": role, "content": str(content).strip()})
            out = {"messages": messages}
        elif ("prompt" in record and "response" in record) or (
            "instruction" in record and ("output" in record or "response" in record)
        ):
            prompt = str(record.get("prompt") or record.get("instruction") or "").strip()
            extra_input = str(record.get("input") or "").strip()
            if extra_input:
                prompt = f"{prompt}\n{extra_input}".strip()
            response = str(record.get("response") or record.get("output") or "").strip()
            out = {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]}
        elif isinstance(record.get("question"), str) and isinstance(record.get("answer"), str):
            out = {
                "messages": [
                    {"role": "user", "content": record["question"].strip()},
                    {"role": "assistant", "content": record["answer"].strip()},
                ]
            }
        elif "text" in record:
            out = {"text": str(record.get("text") or "")}
        else:
            return None
        out["provenance"] = provenance
        if record.get("id") is not None:
            out["id"] = record["id"]
        return out

    @classmethod
    def format_records(cls, records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted = []
        for record in records:
            item = cls.format_record(record)
            if item is not None:
                formatted.append(item)
        return formatted


class DatasetValidator:
    """Schema and semantic validation for text and SFT conversation records."""

    def __init__(
        self,
        require_user_assistant: bool = True,
        allow_empty_text: bool = False,
        max_chars: int | None = None,
    ) -> None:
        self.require_user_assistant = require_user_assistant
        self.allow_empty_text = allow_empty_text
        self.max_chars = max_chars

    def validate_record(self, index: int, record: dict[str, Any]) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if record.get("_malformed"):
            return [ValidationIssue(index, "_malformed", str(record.get("_error") or "malformed record"))]
        if not isinstance(record, dict):
            return [ValidationIssue(index, "record", "record must be an object")]
        messages = record.get("messages")
        if messages is not None:
            if not isinstance(messages, list) or not messages:
                issues.append(ValidationIssue(index, "messages", "messages must be a non-empty list"))
                return issues
            roles: list[str] = []
            for j, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    issues.append(ValidationIssue(index, f"messages[{j}]", "message must be an object"))
                    continue
                role = msg.get("role")
                content = msg.get("content")
                if role not in VALID_ROLES:
                    issues.append(ValidationIssue(index, f"messages[{j}].role", f"invalid role: {role!r}"))
                if not isinstance(content, str) or not content.strip():
                    issues.append(ValidationIssue(index, f"messages[{j}].content", "empty content"))
                elif self.max_chars and len(content) > self.max_chars:
                    issues.append(ValidationIssue(index, f"messages[{j}].content", "content exceeds max_chars"))
                roles.append(str(role))
            if self.require_user_assistant:
                if "user" not in roles or "assistant" not in roles:
                    issues.append(ValidationIssue(index, "messages", "conversation needs at least one user and one assistant message"))
                if roles and roles[-1] != "assistant":
                    issues.append(ValidationIssue(index, "messages", "conversation should end with an assistant message"))
            return issues

        text = record.get("text")
        if text is not None:
            if not isinstance(text, str):
                issues.append(ValidationIssue(index, "text", "text must be a string"))
            elif not text.strip() and not self.allow_empty_text:
                issues.append(ValidationIssue(index, "text", "text is empty"))
            elif self.max_chars and len(text) > self.max_chars:
                issues.append(ValidationIssue(index, "text", "text exceeds max_chars"))
            return issues
        issues.append(ValidationIssue(index, "record", "no recognized text or messages/conversations/prompt-response fields"))
        return issues

    def validate(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        issues: list[ValidationIssue] = []
        for i, record in enumerate(records):
            issues.extend(self.validate_record(i, record))
        invalid_indices = sorted({issue.index for issue in issues})
        return {
            "total": len(records),
            "valid": len(records) - len(invalid_indices),
            "invalid": len(invalid_indices),
            "issues": [issue.to_dict() for issue in issues[:200]],
            "issue_count": len(issues),
        }


class DatasetCleaner:
    """Normalizes and scrubs dataset records while preserving provenance."""

    _EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
    _PHONE = re.compile(r"\+?\d[\d\s()-]{7,}\d")
    _CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

    def __init__(self, scrub_pii: bool = False) -> None:
        self.scrub_pii = scrub_pii
        self._cleaner = TextCleaner(min_chars=1, max_chars=10_000_000, filter_duplicates=False)

    def clean_text(self, text: str) -> str:
        text = self._cleaner.normalize(text)
        if self.scrub_pii:
            text = self._EMAIL.sub("[EMAIL]", text)
            text = self._PHONE.sub("[PHONE]", text)
        return text

    def clean_record(self, record: dict[str, Any]) -> dict[str, Any]:
        out = json.loads(json.dumps(record))
        if isinstance(out.get("messages"), list):
            for msg in out["messages"]:
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    msg["content"] = self.clean_text(msg["content"])
        elif isinstance(out.get("text"), str):
            out["text"] = self.clean_text(out["text"])
        if self.scrub_pii and isinstance(out.get("prompt"), str):
            out["prompt"] = self.clean_text(out["prompt"])
            if isinstance(out.get("response"), str):
                out["response"] = self.clean_text(out["response"])
        return out

    def clean_records(self, records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.clean_record(record) for record in records]


class DatasetDeduplicator:
    """Exact and optional near-duplicate detection using normalized text hashes."""

    @staticmethod
    def _canonical(record: dict[str, Any]) -> str:
        if isinstance(record.get("messages"), list):
            parts = [f"{m.get('role')}:{m.get('content')}" for m in record["messages"] if isinstance(m, dict)]
            text = "\n".join(parts)
        else:
            text = str(record.get("text") or "")
        return re.sub(r"\s+", " ", text).strip().lower()

    @staticmethod
    def _shingles(text: str) -> set[str]:
        words = text.split()
        return {" ".join(words[i : i + 3]) for i in range(max(0, len(words) - 2))} or set(words)

    def deduplicate(
        self,
        records: list[dict[str, Any]],
        near_duplicate: bool = False,
        jaccard_threshold: float = 0.92,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        seen_hashes: set[str] = set()
        seen_shingles: list[set[str]] = []
        unique: list[dict[str, Any]] = []
        exact_duplicates = 0
        near_duplicates = 0
        for record in records:
            canonical = self._canonical(record)
            digest = hashlib.sha256(canonical.encode("utf-8", errors="replace")).hexdigest()
            if digest in seen_hashes:
                exact_duplicates += 1
                continue
            if near_duplicate and canonical:
                shingles = self._shingles(canonical)
                is_near = False
                for existing in seen_shingles:
                    union = len(shingles | existing)
                    if union and len(shingles & existing) / union >= jaccard_threshold:
                        is_near = True
                        break
                if is_near:
                    near_duplicates += 1
                    continue
                seen_shingles.append(shingles)
            seen_hashes.add(digest)
            unique.append(record)
        return unique, {
            "input": len(records),
            "kept": len(unique),
            "exact_duplicates": exact_duplicates,
            "near_duplicates": near_duplicates,
        }


class DatasetSplitter:
    """Deterministic, leakage-safe train/validation/test splitter."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    @staticmethod
    def _group_key(record: dict[str, Any], index: int) -> str:
        if record.get("group_id") is not None:
            return str(record["group_id"])
        if record.get("id") is not None:
            return str(record["id"])
        canonical = json.dumps(record, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def split(
        self,
        records: list[dict[str, Any]],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int | None = None,
        ratios: tuple[float, float, float] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        if ratios is not None:
            train_ratio, val_ratio, test_ratio = ratios
        if min(train_ratio, val_ratio, test_ratio) < 0:
            raise ValueError("split ratios must be non-negative")
        total = train_ratio + val_ratio + test_ratio
        if total <= 0:
            raise ValueError("split ratios must sum to a positive value")

        groups: dict[str, list[dict[str, Any]]] = {}
        for i, record in enumerate(records):
            groups.setdefault(self._group_key(record, i), []).append(record)
        keys = list(groups.keys())
        rng = random.Random(self.seed if seed is None else seed)
        rng.shuffle(keys)

        n = len(keys)
        raw = {
            "train": n * train_ratio / total,
            "val": n * val_ratio / total,
            "test": n * test_ratio / total,
        }
        counts = {name: int(math.floor(value)) for name, value in raw.items()}
        remaining = n - sum(counts.values())
        order = sorted(raw, key=lambda name: (raw[name] - counts[name], name == "train"), reverse=True)
        for i in range(remaining):
            counts[order[i % len(order)]] += 1

        active = [name for name, ratio in (("train", train_ratio), ("val", val_ratio), ("test", test_ratio)) if ratio > 0]
        if n >= len(active):
            for name in active:
                if counts[name] == 0:
                    donor = max(active, key=lambda k: counts[k])
                    if counts[donor] > 1:
                        counts[donor] -= 1
                        counts[name] += 1

        split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        cursor = 0
        for name in ("train", "val", "test"):
            for key in keys[cursor : cursor + counts[name]]:
                split_records[name].extend(groups[key])
            cursor += counts[name]
        # Sanity check: no group can appear in multiple splits by construction.
        return split_records


class TokenLengthAnalyzer:
    """Computes token-length statistics using a provided tokenizer or whitespace fallback."""

    @staticmethod
    def _record_text(record: dict[str, Any]) -> str:
        if isinstance(record.get("messages"), list):
            return "\n".join(str(m.get("content", "")) for m in record["messages"] if isinstance(m, dict))
        return str(record.get("text") or "")

    def analyze(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any = None,
        context_length: int | None = None,
    ) -> dict[str, Any]:
        lengths: list[int] = []
        for record in records:
            text = self._record_text(record)
            if tokenizer is not None and hasattr(tokenizer, "encode"):
                length = len(tokenizer.encode(text, add_bos=False, add_eos=False))
            else:
                length = len(text.split())
            lengths.append(length)
        if not lengths:
            return {"count": 0, "min": 0, "max": 0, "mean": 0.0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "total": 0, "over_context_length": 0, "tokenizer": "tokenizer" if tokenizer else "whitespace"}
        ordered = sorted(lengths)

        def pct(p: float) -> int:
            index = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
            return ordered[index]

        result: dict[str, Any] = {
            "count": len(lengths),
            "min": min(lengths),
            "max": max(lengths),
            "mean": round(sum(lengths) / len(lengths), 2),
            "p50": pct(0.50),
            "p90": pct(0.90),
            "p95": pct(0.95),
            "p99": pct(0.99),
            "total": sum(lengths),
            "tokenizer": "tokenizer" if tokenizer else "whitespace",
        }
        if context_length:
            result["context_length"] = context_length
            result["over_context_length"] = sum(1 for n in lengths if n > context_length)
            result["over_context_ratio"] = round(result["over_context_length"] / len(lengths), 4)
        else:
            result["over_context_length"] = 0
        return result


class DatasetAuditor:
    """Audits and writes reproducible train/val/test datasets without training."""

    def __init__(self, seed: int = 42, scrub_pii: bool = False) -> None:
        self.seed = seed
        self.cleaner = DatasetCleaner(scrub_pii=scrub_pii)
        self.validator = DatasetValidator()
        self.deduplicator = DatasetDeduplicator()
        self.splitter = DatasetSplitter(seed=seed)
        self.length_analyzer = TokenLengthAnalyzer()

    def audit(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any = None,
        context_length: int | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        near_duplicate: bool = False,
        source_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        formatted = DatasetFormatter.format_records(records)
        validation = self.validator.validate(formatted)
        valid_indices = {i for i in range(len(formatted))} - {
            issue["index"] for issue in validation["issues"]
        }
        # The validation issue list is capped for readability, so re-validate to
        # determine exact valid records without relying on the truncated list.
        valid_records: list[dict[str, Any]] = []
        for i, record in enumerate(formatted):
            if not self.validator.validate_record(i, record):
                valid_records.append(record)
        cleaned = self.cleaner.clean_records(valid_records)
        unique, dedup_stats = self.deduplicator.deduplicate(cleaned, near_duplicate=near_duplicate)
        splits = self.splitter.split(unique, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio)
        lengths = {
            name: self.length_analyzer.analyze(items, tokenizer=tokenizer, context_length=context_length)
            for name, items in splits.items()
        }
        report = {
            "schema_version": "1.0",
            "seed": self.seed,
            "source": source_info or {},
            "counts": {
                "input": len(records),
                "formatted": len(formatted),
                "invalid": validation["invalid"],
                "after_clean": len(cleaned),
                "after_dedup": len(unique),
                **{f"{name}_records": len(items) for name, items in splits.items()},
            },
            "validation": validation,
            "deduplication": dedup_stats,
            "splits": {"train_ratio": train_ratio, "val_ratio": val_ratio, "test_ratio": test_ratio},
            "token_lengths": lengths,
            "provenance_sources": dict(Counter(r.get("provenance", {}).get("source", "unknown") for r in unique)),
            "validation_loss": None,
            "notes": "Audit only. Test split must never be used for training.",
        }
        return {"report": report, "splits": splits}

    def run(
        self,
        source: str | Path,
        output_dir: str | Path,
        file_format: str | None = None,
        tokenizer: Any = None,
        context_length: int | None = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        max_samples: int | None = None,
        near_duplicate: bool = False,
    ) -> dict[str, Any]:
        records = DatasetLoader.load(source, file_format=file_format, max_samples=max_samples)
        result = self.audit(
            records,
            tokenizer=tokenizer,
            context_length=context_length,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            near_duplicate=near_duplicate,
            source_info={"path": str(source), "format": file_format},
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        for name, items in result["splits"].items():
            target = out / f"{name}.jsonl"
            with open(target, "w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            files[name] = str(target)
        result["report"]["files"] = files
        manifest = out / "manifest.json"
        with open(manifest, "w", encoding="utf-8") as f:
            json.dump(result["report"], f, indent=2, ensure_ascii=False)
        result["report"]["manifest"] = str(manifest)
        return result["report"]
