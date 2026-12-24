"""Generate the Kaggle master notebook for VEYRA-LM pretraining.

The notebook is intentionally thin: it clones the repository, installs the
package, and calls the same CLI / script entry points documented in the repo.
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
# VEYRA-LM Kaggle Training Notebook

This notebook trains the **custom VEYRA-LM Transformer** (not a pretrained
foundation model) and optionally runs the in-repo **VEYRA-Instruct** SFT stage.

Setup:
1. In Kaggle notebook options choose **Accelerator: GPU T4 x2 or P100**.
2. Enable **Internet** so the repository and optional dataset streaming work.
3. Run all cells. Checkpoints and zip archives are written under
   `/kaggle/working/`.

Notes:
- Dataset streaming uses the Hugging Face `datasets` package and streams only
  the requested number of documents.
- Training loss/perplexity values come from your actual run; nothing is
  pre-filled or promised here.
- For LoRA/QLoRA on a pretrained Hugging Face model instead, use
  `configs/finetuning/` and `veyra train qlora` on a CUDA machine.
"""
    ),
    _code(
        """
import subprocess
import sys
import torch
from pathlib import Path

print("PyTorch:", torch.__version__)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, f"({props.total_memory / (1024 ** 3):.1f} GB)")
else:
    print("WARNING: CUDA is not available. Enable a GPU accelerator in Kaggle settings.")
"""
    ),
    _code(
        """
# Clone the repository and install it in editable mode inside Kaggle.
!rm -rf /kaggle/working/Veyra
!git clone https://github.com/shreyashmane-dev/Veyra.git /kaggle/working/Veyra
%cd /kaggle/working/Veyra
!pip install -e . -q
!pip install datasets huggingface_hub -q
!python -m veyra.cli.main system
"""
    ),
    _code(
        """
# Launch pretraining. Adjust steps/docs to fit your session budget.
MODEL = "125m"
STEPS = "2500"
BATCH_SIZE = "8"
NUM_DOCS = "10000"
SAVE_INTERVAL = "500"
MAX_HOURS = "11.2"

cmd = [
    sys.executable,
    "scripts/run_kaggle_pipeline.py",
    "--model", MODEL,
    "--steps", STEPS,
    "--batch-size", BATCH_SIZE,
    "--num-docs", NUM_DOCS,
    "--save-interval", SAVE_INTERVAL,
    "--max-to-keep", "2",
    "--max-hours", MAX_HOURS,
    "--recipe", "veyra_mix",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
"""
    ),
    _code(
        """
# Optional SFT stage on the trained checkpoint (run separately if desired).
# The pretraining script above can also be run with --run-sft to chain this step.
from pathlib import Path

checkpoint = Path("/kaggle/working/veyra_125m/best.pt")
if not checkpoint.exists():
    checkpoint = Path("/kaggle/working/veyra_125m/latest.pt")

if checkpoint.exists():
    cmd = [
        sys.executable,
        "scripts/run_sft_pipeline.py",
        "--base-checkpoint", str(checkpoint),
        "--tokenizer", "/kaggle/working/Veyra/data/tokenizer",
        "--dataset", "all_mix",
        "--steps", "500",
        "--output-dir", "/kaggle/working/checkpoints/veyra_instruct_125m",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
else:
    print("No pretrained checkpoint found; skipping SFT.")
"""
    ),
    _code(
        """
# Offline smoke benchmark (no GPU required). Validation loss remains null in the
# manifest unless supplied from a real validation pass.
!python -m veyra.cli.main evaluate --suite smoke --output /kaggle/working/eval_results
"""
    ),
    _code(
        """
from pathlib import Path

for z in sorted(Path("/kaggle/working").glob("*.zip")):
    print(f"{z.name}  {z.stat().st_size / (1024 * 1024):.2f} MB")
print("Download archives from the Kaggle Output tab.")
"""
    ),
]


nb = {
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 4,
    "cells": cells,
}

targets = [
    Path("kings.ipynb"),
    Path("scripts/kaggle_notebook.ipynb"),
]

for p in targets:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated: {p} ({p.stat().st_size} bytes)")
