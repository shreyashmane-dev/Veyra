"""Generate the Kaggle SFT notebook for VEYRA-Instruct.

The notebook expects a pretrained custom VEYRA-LM checkpoint to be attached as
Kaggle input data (or placed under /kaggle/working). It does not download or
depend on any private third-party kernel.
"""

from __future__ import annotations

import json
from pathlib import Path


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


cells = [
    _md(
        """
# VEYRA-Instruct SFT Notebook

This notebook fine-tunes a pretrained **custom VEYRA-LM** checkpoint with the
in-repo SFT trainer to produce **VEYRA-Instruct**.

Before running:
1. Select **GPU T4 x2** or **P100** and enable **Internet** in Kaggle options.
2. Attach a Kaggle dataset containing your pretrained checkpoint
   (e.g. `/kaggle/input/your-dataset/veyra_125m/best.pt`) and tokenizer directory.
3. Run all cells. If no checkpoint is found the notebook stops explicitly
   instead of training a randomly initialized model.

This path is separate from **VEYRA-Adapter** (LoRA/QLoRA on pretrained Hugging
Face models), which lives in `configs/finetuning/` and `veyra train qlora`.
"""
    ),
    _code(
        """
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
"""
    ),
    _code(
        """
!rm -rf /kaggle/working/Veyra
!git clone https://github.com/shreyashmane-dev/Veyra.git /kaggle/working/Veyra
%cd /kaggle/working/Veyra
!pip install -e . -q
!pip install datasets huggingface_hub -q
"""
    ),
    _code(
        """
from pathlib import Path
import subprocess
import sys

# Locate a pretrained checkpoint attached under /kaggle/input or left in working/.
input_root = Path("/kaggle/input")
working_root = Path("/kaggle/working")
candidates = []
if input_root.exists():
    candidates.extend(sorted(input_root.rglob("best.pt")))
    candidates.extend(sorted(input_root.rglob("model.pt")))
    candidates.extend(sorted(input_root.rglob("latest.pt")))
candidates.extend(
    [
        working_root / "veyra_125m" / "best.pt",
        working_root / "checkpoints" / "veyra_125m" / "best.pt",
    ]
)

checkpoint = next((p for p in candidates if p.exists()), None)
print("Checkpoint:", checkpoint)

# Try to find a matching tokenizer directory; otherwise use the repo tokenizer.
tokenizer_candidates = []
if checkpoint is not None:
    tokenizer_candidates.append(checkpoint.parent / "tokenizer")
    tokenizer_candidates.append(checkpoint.parent.parent / "tokenizer")
tokenizer_candidates.extend(
    [
        Path("/kaggle/working/Veyra/data/tokenizer"),
        Path("/kaggle/input"),
    ]
)
tokenizer_dir = next(
    (p for p in tokenizer_candidates if p.is_dir() and (p / "vocab.json").exists()),
    None,
)
if tokenizer_dir is None and input_root.exists():
    tokenizer_dir = next(
        (p.parent for p in input_root.rglob("vocab.json") if (p.parent / "merges.json").exists()),
        None,
    )
print("Tokenizer:", tokenizer_dir)

if checkpoint is None or tokenizer_dir is None:
    raise SystemExit(
        "Attach a pretrained checkpoint and tokenizer under /kaggle/input before running SFT."
    )

cmd = [
    sys.executable,
    "scripts/run_sft_pipeline.py",
    "--base-checkpoint", str(checkpoint),
    "--tokenizer", str(tokenizer_dir),
    "--dataset", "all_mix",
    "--steps", "500",
    "--batch-size", "8",
    "--output-dir", str(working_root / "checkpoints" / "veyra_instruct_125m"),
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""
    ),
    _code(
        """
from pathlib import Path

output = Path("/kaggle/working/checkpoints/veyra_instruct_125m")
print("Output files:")
for p in sorted(output.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(output)}  ({p.stat().st_size / (1024 * 1024):.2f} MB)")
print()
for z in sorted(Path("/kaggle/working").glob("*.zip")):
    print(f"{z.name}  {z.stat().st_size / (1024 * 1024):.2f} MB")
print("Download the zip from the Kaggle Output tab.")
"""
    ),
]


nb = {
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 4,
    "cells": cells,
}

Path("kaggle_sft_runner").mkdir(parents=True, exist_ok=True)
Path("kaggle_sft_runner/kings.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

meta = {
    "id": "shreyashmane649/veyra-sft-instruct",
    "title": "Veyra SFT Instruct",
    "code_file": "kings.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "false",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "true",
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}
Path("kaggle_sft_runner/kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("SFT Runner updated and metadata saved!")
