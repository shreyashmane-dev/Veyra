from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any
import zipfile


class AdapterError(RuntimeError):
    pass


@dataclass
class AdapterMetadata:
    id: str
    name: str
    base_model: str
    method: str = "qlora"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=list)
    quantized_base: bool = True
    adapter_format: str = "peft"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    base_model_revision: str | None = None
    dataset_manifest: str | None = None
    train_examples: int | None = None
    train_steps: int | None = None
    trainable_parameters: int | None = None
    validation_loss: float | None = None
    train_loss: float | None = None
    package_versions: dict[str, str] = field(default_factory=dict)
    status: str = "ready"
    notes: str = "Base model is unchanged; only adapter weights are stored."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdapterMetadata":
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


class AdapterManager:
    """Discovers, validates, exports and activates PEFT LoRA/QLoRA adapters."""

    def __init__(self, root: str | Path = "adapters") -> None:
        self.root = Path(root)
        self.active_adapter: str | None = None

    @staticmethod
    def _safe_id(value: str) -> str:
        if not value or value in {".", ".."} or "/" in value or "\\" in value:
            raise AdapterError("Adapter id must be a simple directory name")
        return value

    def resolve_path(self, adapter_id_or_path: str | Path) -> Path:
        raw = Path(adapter_id_or_path)
        candidates = [raw] if raw.is_dir() and (raw / "adapter_config.json").exists() else [self.root / self._safe_id(str(adapter_id_or_path))]
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        raise AdapterError(f"Adapter not found: {adapter_id_or_path}")

    def validate_adapter_dir(self, path: str | Path) -> dict[str, Any]:
        directory = Path(path)
        config_file = directory / "adapter_config.json"
        if not config_file.exists():
            raise AdapterError(f"Not a PEFT adapter directory (missing adapter_config.json): {directory}")
        weights = [p for p in (directory / "adapter_model.safetensors", directory / "adapter_model.bin") if p.exists()]
        if not weights:
            raise AdapterError(f"Adapter weights missing in {directory} (expected adapter_model.safetensors/.bin)")
        with open(config_file, "r", encoding="utf-8") as f:
            peft_config = json.load(f)
        meta_file = directory / "veyra_adapter.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                metadata = AdapterMetadata.from_dict(json.load(f))
        else:
            metadata = AdapterMetadata(
                id=directory.name,
                name=directory.name,
                base_model=str(peft_config.get("base_model_name_or_path", "unknown")),
                rank=int(peft_config.get("r", 16)),
                alpha=int(peft_config.get("lora_alpha", 32)),
                dropout=float(peft_config.get("lora_dropout", 0.05)),
                target_modules=list(peft_config.get("target_modules", []) or []),
                quantized_base=bool(peft_config.get("quantization_method")),
            )
        return {
            "id": metadata.id,
            "path": str(directory.resolve()),
            "metadata": metadata.to_dict(),
            "peft_config": peft_config,
            "weights": [str(w.name) for w in weights],
        }

    def list_adapters(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        items: list[dict[str, Any]] = []
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir():
                continue
            if not (directory / "adapter_config.json").exists():
                continue
            try:
                items.append(self.validate_adapter_dir(directory))
            except AdapterError as exc:
                items.append({"id": directory.name, "path": str(directory.resolve()), "error": str(exc)})
        return items

    def inspect(self, adapter_id_or_path: str | Path) -> dict[str, Any]:
        return self.validate_adapter_dir(self.resolve_path(adapter_id_or_path))

    def write_metadata(self, adapter_dir: str | Path, metadata: AdapterMetadata) -> Path:
        directory = Path(adapter_dir)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "veyra_adapter.json"
        with open(target, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2)
        return target

    def load(self, adapter_id_or_path: str | Path) -> dict[str, Any]:
        record = self.inspect(adapter_id_or_path)
        self.active_adapter = record["id"]
        return record

    def unload(self) -> None:
        self.active_adapter = None

    def export(self, adapter_id_or_path: str | Path, target: str | Path, fmt: str = "zip") -> Path:
        record = self.inspect(adapter_id_or_path)
        source = Path(record["path"])
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "dir":
            if target_path.exists():
                raise AdapterError(f"Export target already exists: {target_path}")
            shutil.copytree(source, target_path)
            return target_path
        if fmt != "zip":
            raise AdapterError("fmt must be 'zip' or 'dir'")
        if target_path.suffix != ".zip":
            target_path = target_path.with_suffix(".zip")
        with zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(source.rglob("*")):
                if file.is_file():
                    archive.write(file, arcname=str(Path(source.name) / file.relative_to(source)))
        return target_path
