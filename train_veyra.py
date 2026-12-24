#!/usr/bin/env python3
"""Convenience launcher for VEYRA-LM training commands.

Examples:
    python train_veyra.py --config configs/training/pretrain_tiny.yaml
    python train_veyra.py qlora --dry-run
    python train_veyra.py sft --base-checkpoint checkpoints/veyra_125m/model.pt

All arguments are forwarded to ``python -m veyra.cli.main train ...``.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from veyra.cli.main import main


def run() -> None:
    sys.argv = [sys.argv[0], "train", *sys.argv[1:]]
    main()


if __name__ == "__main__":
    run()
