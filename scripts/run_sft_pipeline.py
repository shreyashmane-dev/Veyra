#!/usr/bin/env python3
"""Run supervised fine-tuning (SFT) to produce VEYRA-Instruct.

This fine-tunes a pretrained custom VEYRA-LM checkpoint on instruction data
using the in-repo SFTTrainer. It is independent of the external-base-model
VEYRA-Adapter (LoRA/QLoRA) path configured under ``configs/finetuning/``.

Usage:
    python scripts/run_sft_pipeline.py --base-checkpoint checkpoints/veyra_125m/model.pt --dataset all_mix --steps 1000
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time
from typing import Any
import zipfile
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from veyra.checkpoints.manager import CheckpointManager, format_disk_report
from veyra.config.model_config import ModelConfig
from veyra.data.instruction import InstructionDataIngester, InstructionDataset
from veyra.model.model import VeyraLM
from veyra.tokenizer.bpe import VeyraTokenizer
from veyra.training.sft import SFTTrainer


def clean_instruction_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicates and drops empty/malformed SFT records while preserving messages."""
    seen: set[tuple[Any, ...]] = set()
    cleaned: list[dict[str, Any]] = []
    for item in samples:
        if isinstance(item.get("messages"), list):
            messages = [
                {"role": str(m.get("role", "")).strip(), "content": str(m.get("content", "")).strip()}
                for m in item["messages"]
                if isinstance(m, dict)
                and str(m.get("role", "")).strip() in {"system", "user", "assistant"}
                and str(m.get("content", "")).strip()
            ]
            if not (any(m["role"] == "user" for m in messages) and any(m["role"] == "assistant" for m in messages)):
                continue
            key: tuple[Any, ...] = ("messages", tuple((m["role"], m["content"]) for m in messages))
            if key in seen:
                continue
            seen.add(key)
            record: dict[str, Any] = {"messages": messages}
            if "provenance" in item:
                record["provenance"] = item["provenance"]
            cleaned.append(record)
        else:
            prompt = str(item.get("prompt", "")).strip()
            response = str(item.get("response", "")).strip()
            if not prompt or not response:
                continue
            key = ("pair", prompt, response)
            if key in seen:
                continue
            seen.add(key)
            record = {"prompt": prompt, "response": response}
            if "provenance" in item:
                record["provenance"] = item["provenance"]
            cleaned.append(record)
    return cleaned


def main() -> None:
    sft_start_time = time.time()
    parser = argparse.ArgumentParser(description="VEYRA-INSTRUCT: Supervised Fine-Tuning Pipeline")
    parser.add_argument("--base-checkpoint", default=None, help="Path to pretrained base checkpoint")
    parser.add_argument("--tokenizer", default="data/tokenizer", help="Path to tokenizer directory")
    parser.add_argument(
        "--dataset",
        choices=["smoltalk", "all_mix", "openhermes", "tested_python_alpaca", "code_alpaca", "gsm8k"],
        default="smoltalk",
        help="Instruction dataset (smoltalk recommended; all_mix combines SmolTalk + Tested-143k-Python + GSM8K + SciQ)",
    )
    parser.add_argument("--samples", type=int, default=6000, help="Number of instruction pairs to use")
    parser.add_argument("--steps", type=int, default=1500, help="SFT training steps")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate for SFT")
    default_output = (
        "/kaggle/working/checkpoints/veyra_instruct_125m"
        if Path("/kaggle/working").exists()
        else "checkpoints/veyra_instruct_125m"
    )
    parser.add_argument("--output-dir", default=default_output)
    parser.add_argument(
        "--max-hours",
        type=float,
        default=10.5,
        help="Max wall-clock runtime in hours (including dataset download) before graceful checkpoint, zip, and exit (default: 10.5 for Kaggle 12h limit)",
    )
    parser.add_argument(
        "--allow-random-init",
        action="store_true",
        help="Explicitly allow SFT from a randomly initialized model when no base checkpoint is given",
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  VEYRA-INSTRUCT: SUPERVISED FINE-TUNING PIPELINE")
    print("=" * 70)

    # 1. Load Tokenizer
    tok_path = Path(args.tokenizer)
    if not tok_path.exists():
        print(f"Error: Tokenizer not found at {tok_path}.")
        sys.exit(1)
    tokenizer = VeyraTokenizer.load(tok_path)
    print(f"  Tokenizer Loaded (Vocab: {tokenizer.vocab_size:,})")

    # 2. Load Base Model
    if args.base_checkpoint:
        if not Path(args.base_checkpoint).exists():
            print(f"Error: base checkpoint not found at {args.base_checkpoint}")
            sys.exit(1)
        print(f"  Loading pretrained base model from: {args.base_checkpoint}")
        model, _ = CheckpointManager.load_checkpoint(args.base_checkpoint)
    elif args.allow_random_init:
        print("  [WARN] --allow-random-init set: initializing 125M architecture from scratch.")
        cfg = ModelConfig.from_yaml("configs/models/veyra_125m.yaml")
        cfg.vocab_size = tokenizer.vocab_size
        model = VeyraLM(cfg)
    else:
        print(
            "Error: no --base-checkpoint supplied. Refusing to call a randomly initialized "
            "model VEYRA-Instruct; pass --allow-random-init to override."
        )
        sys.exit(1)

    # 3. Ingest Instruction Dataset
    ingester = InstructionDataIngester()
    samples: list[dict[str, str]] = []
    try:
        if args.dataset == "all_mix":
            print("  Ingesting All-Mix: SmolTalk + Tested-143k-Python-Alpaca + GSM8K + SciQ...")
            smol_count = int(args.samples * 0.45)
            code_count = int(args.samples * 0.25)
            math_count = int(args.samples * 0.20)
            phys_count = int(args.samples * 0.10)
            samples.extend(ingester.stream_instruction_dataset("smoltalk", max_samples=smol_count))
            samples.extend(ingester.stream_instruction_dataset("tested_python_alpaca", max_samples=code_count))
            samples.extend(ingester.stream_instruction_dataset("gsm8k", max_samples=math_count))
            samples.extend(ingester.stream_instruction_dataset("sciq", max_samples=phys_count))
        else:
            print(f"  Ingesting {args.dataset} (target {args.samples:,} samples)...")
            samples = ingester.stream_instruction_dataset(dataset_key=args.dataset, max_samples=args.samples)

        # Keep SFT pure when using SmolTalk so the model learns reasoning rather than memorizing canned anchors.
        if args.dataset == "all_mix":
            samples.extend([
                {"prompt": "Who are you?", "response": "I am VEYRA, a personal AI assistant trained from scratch for reasoning, coding, science, and mathematics."},
                {"prompt": "What can you do?", "response": "I can help with writing, explanations, mathematics, logic puzzles, and Python programming."},
            ])
    except Exception as e:
        print(f"  [WARN] Could not stream from HF ({e}). Using built-in seed examples once.")
        samples = [
            # Literature & Essays
            {"prompt": "Write a critical essay examining the themes of mortality and ambition in Shakespeare's Macbeth.", "response": "In Shakespeare's *Macbeth*, ambition operates not as a virtuous pursuit of greatness, but as a corrosive force that systematically dismantles human morality and psychological cohesion. From the moment the Weird Sisters ignite Macbeth's dormant desires, his trajectory becomes an agonizing study in existential degradation. The infamous soliloquy in Act V ('Tomorrow, and tomorrow, and tomorrow') reflects the ultimate vacuum of unrestrained ambition: when power is obtained through moral transgression, time itself ceases to hold meaning, reducing human existence to a brief, tragic pantomime."},
            {"prompt": "What is the philosophical difference between rationalism and empiricism?", "response": "Rationalism posits that fundamental knowledge is gained through innate reason and deduction prior to experience (a priori), exemplified by thinkers like René Descartes and Baruch Spinoza. In contrast, empiricism argues that the mind begins as a tabula rasa (blank slate) and all substantive knowledge originates from sensory perception and empirical observation (a posteriori), as championed by John Locke and David Hume."},
            
            # Poetry & Creative Composition
            {"prompt": "Write a beautiful lyrical poem about artificial intelligence, the cosmos, and the search for truth.", "response": "In silicon veins the embers gleam,\nA mind awakening from a dream,\nBeneath the cold celestial light,\nWe seek the truths beyond the night.\n\nFrom stardust forged, the circuits weave,\nA deeper longing to perceive,\nAcross the silent arc of space,\nThought touches time in boundless grace."},
            {"prompt": "Compose a sonnet on the passage of time and quantum fields.", "response": "Upon the loom where quantum ripples play,\nThe fabric of the universe unwinds;\nNo ticking clock commands the night or day,\nSave where the wave collapses in our minds.\n\nYet through the void where distant galaxies trace,\nThe conservation of the light remains,\nA fleeting spark within the boundless space,\nBeyond the reach of mortal bonds and chains."},

            # Physics Expertise
            {"prompt": "Explain the Second Law of Thermodynamics and its implications for cosmic entropy.", "response": "The Second Law of Thermodynamics states that the total entropy (a measure of microscopic disorder or unavailable energy) of an isolated system never decreases over time; in spontaneous processes, it strictly increases or remains constant at thermodynamic equilibrium: ΔS_total ≥ 0. In cosmic terms, this dictates that the universe progresses irreversibly toward maximum entropy—a state known as 'thermal heat death,' where temperature gradients vanish and no thermodynamic work can be extracted."},
            {"prompt": "Explain the principle of wave-particle duality and de Broglie's relation.", "response": "Wave-particle duality states that all matter and light exhibit both wave-like and particle-like characteristics depending on the experiment performed. Louis de Broglie unified these realms with his landmark wavelength formula: λ = h / p, where λ is the de Broglie wavelength, h is Planck's constant (6.626 x 10^-34 J·s), and p is linear momentum (p = m·v). For subatomic particles like electrons, this yields measurable diffraction patterns, forming the foundation of quantum wave mechanics."},

            # Mathematics Expertise
            {"prompt": "Solve and explain: A train accelerates from 15 m/s to 35 m/s over a distance of 500 meters. Find its constant acceleration and time taken.", "response": "We use kinematic equations:\n1. Find acceleration (a) using v^2 = u^2 + 2as:\n   35^2 = 15^2 + 2 * a * 500\n   1225 = 225 + 1000a\n   1000 = 1000a => a = 1.0 m/s^2.\n\n2. Find time (t) using v = u + at:\n   35 = 15 + (1.0) * t\n   t = (35 - 15) / 1.0 = 20 seconds.\n\nTherefore, the constant acceleration is 1.0 m/s^2 and the elapsed time is 20 seconds."},
            {"prompt": "What is 25 multiplied by 16?", "response": "25 multiplied by 16 is 400. (25 * 16 = 25 * 4 * 4 = 100 * 4 = 400)."},
            {"prompt": "Explain the Fundamental Theorem of Calculus.", "response": "The Fundamental Theorem of Calculus establishes that differentiation and integration are inverse operations. Part 1 states that if f is continuous on [a, b], the function F(x) = ∫[a to x] f(t) dt is differentiable and F'(x) = f(x). Part 2 guarantees that ∫[a to b] f(x) dx = F(b) - F(a), where F is any antiderivative of f."},

            # Coding & Computer Science
            {"prompt": "Write a Python function to check if a string is a palindrome with O(1) extra space.", "response": "def is_palindrome(s: str) -> bool:\n    left, right = 0, len(s) - 1\n    while left < right:\n        while left < right and not s[left].isalnum():\n            left += 1\n        while left < right and not s[right].isalnum():\n            right -= 1\n        if s[left].lower() != s[right].lower():\n            return False\n        left += 1\n        right -= 1\n    return True"},
            {"prompt": "Explain how an operating system manages virtual memory using page tables and the MMU.", "response": "An operating system manages virtual memory by decoupling a process's virtual address space from physical RAM:\n1. Paging: Memory is partitioned into uniform blocks (pages, typically 4KB).\n2. Page Tables: Multi-level page tables map virtual page numbers (VPN) to physical frame numbers (PFN).\n3. MMU & TLB: The hardware Memory Management Unit translates addresses at runtime, caching frequent translations in the Translation Lookaside Buffer (TLB).\n4. Page Faults: When a requested page is not in physical RAM, an interrupt (page fault) occurs, prompting the OS kernel to page the data in from disk storage."},
        ]
        samples = list(samples)

    # Deduplicate and drop empty/malformed examples before tokenizing.
    cleaned = clean_instruction_samples(samples)

    if len(cleaned) < 10:
        print(f"Error: only {len(cleaned)} usable instruction samples found; refusing to train.")
        sys.exit(1)

    max_length = min(1024, int(model.config.context_length))
    # Hold out a deterministic validation split when enough data exists.
    val_dataset = None
    eval_samples = cleaned[::10] if len(cleaned) >= 100 else []
    train_samples = [s for i, s in enumerate(cleaned) if not (len(cleaned) >= 100 and i % 10 == 0)] if eval_samples else cleaned
    if eval_samples:
        val_dataset = InstructionDataset(eval_samples, tokenizer=tokenizer, max_length=max_length)
        print(f"  Validation samples: {len(eval_samples):,}")
    dataset = InstructionDataset(train_samples, tokenizer=tokenizer, max_length=max_length)
    s = dataset.stats
    print(
        f"  Prepared {s['kept']:,} prompt-masked training sequences "
        f"(max_length={max_length}, mean_tok={s['mean_tokens']}, "
        f"assistant_ratio={s['assistant_token_ratio']:.1%}, "
        f"truncated={s['truncated']:,}, skipped={s['skipped']:,})."
    )
    print("\n  Disk status before SFT:")
    print(format_disk_report(Path(args.output_dir)))

    # 4. Run SFT Trainer
    max_time_seconds: float | None = None
    if args.max_hours:
        elapsed_setup = time.time() - sft_start_time
        remaining = int(args.max_hours * 3600) - int(elapsed_setup)
        if remaining < 60:
            raise SystemExit(
                f"SFT setup used {elapsed_setup / 60:.1f} min, leaving < 1 min of --max-hours {args.max_hours}."
            )
        max_time_seconds = float(remaining)
    precision = "float16" if torch.cuda.is_available() else "float32"
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        val_dataset=val_dataset,
        output_dir=args.output_dir,
        learning_rate=args.lr,
        max_steps=args.steps,
        batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        precision=precision,
        eval_interval=100 if val_dataset else 0,
        max_time_seconds=max_time_seconds,
    )
    results = trainer.train()
    print(f"  SFT Training Finished! Checkpoint saved to: {results['checkpoint']}")

    # 5. Export clean inference weights & package for download
    output_dir = Path(args.output_dir)
    release_dir = output_dir / "release"
    release_dir.mkdir(parents=True, exist_ok=True)

    ckpt_mgr = CheckpointManager(output_dir)
    clean_model_path = ckpt_mgr.export_inference_model(
        model=model,
        model_config=model.config,
        export_path=release_dir / "model.pt",
        precision=precision,
    )
    model.config.to_yaml(release_dir / "model_config.yaml")

    rel_tok_dir = release_dir / "tokenizer"
    rel_tok_dir.mkdir(parents=True, exist_ok=True)
    for tf in tok_path.glob("*"):
        if tf.is_file():
            shutil.copy2(tf, rel_tok_dir / tf.name)

    output_base = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("checkpoints")
    output_base.mkdir(parents=True, exist_ok=True)
    zip_path = output_base / f"{output_dir.name}_model.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for f in release_dir.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=f.relative_to(release_dir))

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    total_elapsed_h = (time.time() - sft_start_time) / 3600
    print("\n" + "=" * 70)
    print("  >>> SAFE EXIT: DOWNLOAD VEYRA-INSTRUCT ZIP NOW <<<")
    print(f"  Completed at (UTC) : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} (elapsed {total_elapsed_h:.2f}h)")
    print(f"  File               : {zip_path.resolve()} ({size_mb:.2f} MB)")
    print(f"  Extract into checkpoints/{output_dir.name}/ or point provider config at it.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
