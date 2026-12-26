#!/usr/bin/env python3
"""Automated Kaggle/GPU pipeline runner for VEYRA-LM pretraining.

Usage inside a Kaggle notebook (or a CUDA machine):
    !python scripts/run_kaggle_pipeline.py --model 125m --steps 2500

This trains the project's own Transformer (VEYRA-LM), not a pretrained
foundation model. The optional --run-sft stage chains into the in-repo
VEYRA-Instruct SFT pipeline.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile
import torch

# Ensure repository root is in sys.path regardless of execution directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from veyra.checkpoints.manager import CheckpointManager, format_disk_report
from veyra.config.dataset_config import DatasetMixConfig, DatasetSourceConfig
from veyra.config.model_config import ModelConfig
from veyra.config.training_config import TrainingConfig
from veyra.data.kaggle import KaggleDatasetAdapter
from veyra.data.pipeline import DatasetPipeline, ShardedTokenDataset
from veyra.model.model import VeyraLM
from veyra.tokenizer.bpe import VeyraTokenizer
from veyra.training.trainer import Trainer


def main() -> None:
    pipeline_start_time = time.time()
    parser = argparse.ArgumentParser(description="VEYRA-LM Kaggle/GPU training pipeline")
    parser.add_argument("--model", choices=["tiny", "125m", "350m"], default="125m", help="Target model architecture")
    parser.add_argument("--steps", type=int, default=None, help="Override maximum training steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size")
    parser.add_argument("--save-interval", type=int, default=None, help="Steps between periodic checkpoint saves")
    parser.add_argument("--max-to-keep", type=int, default=2, help="Number of rolling step checkpoints to retain (prevents Kaggle disk overflow)")
    parser.add_argument("--vocab-size", type=int, default=8192, help="Vocabulary size for tokenizer (default: 8192)")
    parser.add_argument(
        "--recipe",
        choices=["veyra_mix", "fineweb_edu", "cosmopedia", "finemath", "the_stack", "none", "auto"],
        default="auto",
        help="Pretraining dataset recipe to stream, or 'none' to use only local data/raw files",
    )
    parser.add_argument("--num-docs", type=int, default=10000, help="Number of documents to stream")
    parser.add_argument("--skip-docs", type=int, default=0, help="Skip the first N valid documents before collecting (for fresh Session 2+ continuation data)")
    parser.add_argument("--lr", type=float, default=None, help="Optional override for peak learning rate")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt file to resume training from, 'auto', or 'none'")
    parser.add_argument(
        "--resume-zip-mode",
        choices=["full", "latest_only", "none"],
        default="full",
        help="What to include in *_resume_checkpoint.zip: 'full' (latest+best), 'latest_only' (smaller for Kaggle 20 GB disk), or 'none'",
    )
    parser.add_argument(
        "--cleanup-raw",
        choices=["auto", "always", "never"],
        default="auto",
        help="Delete streamed data/raw/*.jsonl after tokenizer+sharding finish ('auto' deletes on Kaggle to save disk)",
    )
    parser.add_argument("--max-hours", type=float, default=10.5, help="Max total wall-clock runtime in hours (including setup/streaming) before graceful checkpoint, zip, and exit (default: 10.5 for 12h Kaggle limit)")
    parser.add_argument("--run-sft", action="store_true", help="Automatically run SFT instruction tuning immediately after pretraining")
    parser.add_argument("--sft-steps", type=int, default=1500, help="Number of SFT steps if --run-sft is enabled (default: 1500)")
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional Hugging Face repo ID (e.g. username/veyra-125m) to push model")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face user access token (prefer HF_TOKEN env var)")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  VEYRA-LM: KAGGLE/GPU TRAINING PIPELINE")
    print("=" * 70)

    # 1. GPU Check
    if not torch.cuda.is_available():
        print("[WARNING] CUDA is not available. Please enable GPU Accelerator in Kaggle Notebook settings (T4 x2 or P100).")
    else:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU Detected: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        print(f"  PyTorch CUDA Version: {torch.version.cuda}")

    # 2. Working paths
    is_kaggle = KaggleDatasetAdapter.is_running_on_kaggle()
    candidates = [
        Path("/kaggle/working/Veyra"),
        Path("/kaggle/working/veyra"),
        Path.cwd(),
    ]
    root_dir = next((c for c in candidates if (c / "configs").exists()), Path.cwd())
    output_base = Path("/kaggle/working") if is_kaggle else Path("checkpoints")
    output_dir = output_base / f"veyra_{args.model}"
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_tmp in output_dir.glob(".tmp_*.pt"):
        stale_tmp.unlink(missing_ok=True)

    # 3. Discover Kaggle input datasets
    adapter = KaggleDatasetAdapter(raw_data_dir=root_dir / "data" / "raw")
    discovered = adapter.discover_kaggle_input_datasets() if is_kaggle else {}
    raw_files = list((root_dir / "data" / "raw").glob("*.txt")) + list((root_dir / "data" / "raw").glob("*.jsonl"))

    print(f"\n[1/5] Preparing Datasets...")
    if discovered:
        print(f"  Discovered {len(discovered)} Kaggle Input Datasets:")
        for name, p in discovered.items():
            print(f"    - {name}: {p}")
            try:
                src_files = (
                    [p]
                    if p.is_file()
                    else (list(p.glob("*.txt")) + list(p.glob("*.jsonl")) + list(p.glob("*.csv")))
                )
                suffix = src_files[0].suffix if src_files else ".txt"
                staged = adapter.stage_kaggle_dataset(name, f"{name}{suffix}")
                raw_files.append(staged)
            except Exception as e:
                print(f"      Could not auto-stage {name}: {e}")
    else:
        print(f"  Using local raw datasets in {root_dir / 'data' / 'raw'}")

    total_raw_bytes = sum(f.stat().st_size for f in raw_files if f.exists())
    recipe = args.recipe
    if recipe == "auto":
        recipe = "veyra_mix" if total_raw_bytes < 100_000 else "none"

    streamed_files: list[Path] = []
    if recipe != "none":
        print(f"\n  Activating dataset recipe: [{recipe}] (FineWeb-Edu, Cosmopedia, FineMath, The Stack)...")
        try:
            from veyra.data.hf_streamer import PretrainingDatasetIngester

            ingester = PretrainingDatasetIngester(raw_dir=root_dir / "data" / "raw")
            if recipe == "veyra_mix":
                paths = ingester.build_veyra_curated_recipe(total_docs=args.num_docs, skip_docs=max(0, args.skip_docs))
                streamed_files.extend(paths)
                raw_files.extend(paths)
            else:
                p = ingester.stream_dataset(recipe, num_documents=args.num_docs, skip_documents=max(0, args.skip_docs))
                streamed_files.append(p)
                raw_files.append(p)
        except Exception as e:
            print(f"  [WARN] Streaming failed: {e}")
            if not raw_files:
                try:
                    from scripts.download_pretraining_data import download_file, DATASET_URLS
                    dl_path = root_dir / "data" / "raw" / "tinystories_pretrain.txt"
                    download_file(DATASET_URLS["tinystories_sample"], dl_path, max_bytes=20 * 1024 * 1024)
                    if dl_path.exists():
                        streamed_files.append(dl_path)
                        raw_files.append(dl_path)
                except Exception as e2:
                    print(f"  [ERROR] Fallback download failed: {e2}")
            if not raw_files:
                print(
                    "  [ERROR] No usable training data. Attach a Kaggle dataset, "
                    "install the 'datasets' extra, or place files under data/raw/."
                )
                sys.exit(1)
            print("  Continuing with local raw files already present under data/raw/.")

    # Deduplicate raw_files
    raw_files = list({f.resolve(): f for f in raw_files if f.exists()}.values())

    # 4. Train or load Tokenizer
    tok_dir = root_dir / "data" / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[2/5] Building VeyraTokenizer...")
    target_vocab = args.vocab_size if args.model != "tiny" else 1024

    should_train = True
    if (tok_dir / "vocab.json").exists() and (tok_dir / "merges.json").exists():
        existing_tok = VeyraTokenizer.load(tok_dir)
        if existing_tok.vocab_size >= target_vocab:
            print(f"  Existing VeyraTokenizer found in {tok_dir} with sufficient vocab ({existing_tok.vocab_size:,}). Loading...")
            tokenizer = existing_tok
            should_train = False
        else:
            print(f"  Existing tokenizer has only {existing_tok.vocab_size:,} tokens (< target {target_vocab:,}). Training new high-capacity tokenizer...")

    if should_train:
        all_texts = []
        for rf in raw_files:
            try:
                with open(rf, "r", encoding="utf-8", errors="replace") as f:
                    if rf.suffix == ".jsonl":
                        for line_idx, line in enumerate(f):
                            if line_idx >= 400:
                                break
                            rec = json.loads(line)
                            if "text" in rec:
                                all_texts.append(rec["text"][:1500])
                    else:
                        sample_text = f.read(1 * 1024 * 1024)
                        if sample_text:
                            all_texts.append(sample_text)
            except Exception:
                pass

        tokenizer = VeyraTokenizer(vocab_size=target_vocab)
        print(f"  Training tokenizer from {len(all_texts)} text blocks (target vocab: {target_vocab})...")
        tokenizer.train_from_texts(all_texts, min_frequency=2, show_progress=True)
        tokenizer.save(tok_dir)
        print(f"  VeyraTokenizer trained successfully! Final vocab size: {tokenizer.vocab_size}")

    # 5. Preprocess & Shard
    print(f"\n[3/5] Preprocessing and Sharding Datasets...")
    shards_dir = root_dir / "data" / "shards"
    sources = []
    for rf in raw_files:
        fmt = "jsonl" if rf.suffix == ".jsonl" else ("csv" if rf.suffix == ".csv" else "txt")
        sources.append(
            DatasetSourceConfig(
                name=rf.stem,
                source_type="local",
                path_or_identifier=str(rf),
                file_format=fmt,
                text_column="text",
            )
        )
    mix_cfg = DatasetMixConfig(
        tokenizer_path=str(tok_dir),
        max_sequence_length=128 if args.model == "tiny" else 512,
        sources=sources,
    )
    pipeline = DatasetPipeline(tokenizer)
    stats = pipeline.process_and_shard(mix_cfg, shards_dir)
    print(f"  Sharding complete: {stats['train_sequences']} train sequences, {stats['val_sequences']} val sequences.")

    should_cleanup_raw = args.cleanup_raw == "always" or (args.cleanup_raw == "auto" and is_kaggle)
    if should_cleanup_raw and streamed_files:
        freed_bytes = 0
        for sf in streamed_files:
            if sf.exists() and sf.name != "bootstrap_corpus.txt":
                try:
                    freed_bytes += sf.stat().st_size
                    sf.unlink(missing_ok=True)
                except OSError:
                    pass
        if freed_bytes > 0:
            print(f"  Cleaned up streamed raw files after sharding (freed {freed_bytes / (1024**2):.1f} MB).")
    print("\n  Disk status before training:")
    print(format_disk_report(output_dir))

    # 6. Load Training Config & Model
    print(f"\n[4/5] Initializing VEYRA-LM Architecture ({args.model})...")
    model_cfg_candidates = [
        root_dir / "configs" / "models" / f"veyra_{args.model}.yaml",
    ]
    model_cfg_path = next(p for p in model_cfg_candidates if p.exists())
    model_cfg = ModelConfig.from_yaml(model_cfg_path)
    model_cfg.vocab_size = tokenizer.vocab_size
    model_cfg.context_length = mix_cfg.max_sequence_length

    train_cfg_candidates = [
        root_dir / "configs" / "training" / f"pretrain_{args.model}_kaggle.yaml",
        root_dir / "configs" / "training" / f"pretrain_{args.model}.yaml",
    ]
    train_cfg_path = next(p for p in train_cfg_candidates if p.exists())
    train_cfg = TrainingConfig.from_yaml(train_cfg_path)
    train_cfg.output_dir = str(output_dir)
    train_cfg.max_to_keep = max(1, int(args.max_to_keep))
    train_cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.max_hours:
        elapsed_setup = time.time() - pipeline_start_time
        total_budget_sec = int(args.max_hours * 3600)
        remaining_budget_sec = total_budget_sec - int(elapsed_setup)
        if remaining_budget_sec < 60:
            raise SystemExit(
                f"Setup/streaming used {elapsed_setup / 60:.1f} min, leaving < 1 min of --max-hours {args.max_hours}. "
                "Increase --max-hours or reduce --num-docs."
            )
        if args.run_sft:
            train_cfg.max_time_seconds = max(60, int(remaining_budget_sec * 0.65))
        else:
            train_cfg.max_time_seconds = remaining_budget_sec
    else:
        train_cfg.max_time_seconds = None

    if args.steps:
        train_cfg.max_steps = args.steps
    if args.batch_size:
        train_cfg.batch_size = args.batch_size
    if args.save_interval:
        train_cfg.save_interval = args.save_interval
    if args.lr:
        train_cfg.learning_rate = args.lr
        train_cfg.min_learning_rate = min(train_cfg.min_learning_rate, args.lr * 0.1)

    model = VeyraLM(model_cfg)
    print(f"  Model Parameters: {model.get_num_params():,}")
    if train_cfg.max_time_seconds:
        deadline_utc = (datetime.now(timezone.utc) + timedelta(seconds=train_cfg.max_time_seconds)).strftime("%Y-%m-%d %H:%M UTC")
        elapsed_min = (time.time() - pipeline_start_time) / 60
        if args.run_sft:
            print(
                f"  Session Timeout Guard: Setup took {elapsed_min:.1f}m | "
                f"Pretrain {train_cfg.max_time_seconds / 3600:.2f}h (until {deadline_utc}) | "
                f"Remaining reserved for SFT + zip inside {args.max_hours:.2f}h"
            )
        else:
            print(
                f"  Session Timeout Guard: Setup took {elapsed_min:.1f}m | "
                f"Training stops cleanly in {train_cfg.max_time_seconds / 3600:.2f}h ({deadline_utc}) "
                "to checkpoint, zip, and exit before Kaggle's 12h cutoff"
            )

    train_shards = list((shards_dir / "train").glob("*.pt"))
    val_shards = list((shards_dir / "val").glob("*.pt"))
    train_ds = ShardedTokenDataset(train_shards, seq_length=model_cfg.context_length)
    val_ds = ShardedTokenDataset(val_shards, seq_length=model_cfg.context_length) if val_shards else None

    # 7. Execute Training (Progress saved every save_interval steps; rolling checkpoints prevent disk overflow)
    print(f"\n[5/5] Launching Training Loop on {train_cfg.device.upper()}...")
    print(f"  Step Progress Saved Every: {train_cfg.save_interval} steps")
    print(f"  Rolling Checkpoints Kept : {args.max_to_keep} (plus best.pt and latest.pt)")
    trainer = Trainer(
        model=model,
        training_config=train_cfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
    )

    resume_target = args.resume
    if resume_target and resume_target.lower() == "none":
        resume_target = None
    elif not resume_target or resume_target.lower() == "auto":
        resume_target = None
        # Check if a previous checkpoint for this model size exists to resume automatically
        other_sizes = {"tiny", "125m", "350m"} - {args.model}
        candidates_to_resume = [
            output_dir / "latest.pt",
            output_dir / "best.pt",
            Path("/kaggle/working/checkpoints") / f"veyra_{args.model}" / "latest.pt",
            Path("/kaggle/working") / f"veyra_{args.model}" / "latest.pt",
        ]
        # Also check /kaggle/input for any attached previous session datasets
        if is_kaggle:
            input_ckpts = list(Path("/kaggle/input").rglob("*latest.pt")) + list(Path("/kaggle/input").rglob("*best.pt"))
            for p in sorted(input_ckpts):
                p_str = str(p).lower()
                if args.model.lower() in p_str or not any(s in p_str for s in other_sizes):
                    candidates_to_resume.append(p)

        for c in candidates_to_resume:
            if c.exists():
                resume_target = str(c)
                print(f"  [AUTO-RESUME] Found existing checkpoint: {resume_target}")
                break

    if resume_target and Path(resume_target).exists():
        print(f"  Resuming training state from: {resume_target}")
        trainer.resume_from_checkpoint(resume_target)

    trainer.train()

    # 8. Package Artifacts: Separate Lightweight Model from Full Resume Checkpoint
    print("\n" + "=" * 70)
    print("  PACKAGING ARTIFACTS FOR RELIABLE DOWNLOAD")
    print("=" * 70)

    # 8A. Lightweight Inference Release Package (NO optimizer state)
    release_dir = output_base / f"veyra_{args.model}_release"
    release_dir.mkdir(parents=True, exist_ok=True)
    release_tok_dir = release_dir / "tokenizer"
    release_tok_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer
    for tf in tok_dir.glob("*"):
        if tf.is_file():
            shutil.copy2(tf, release_tok_dir / tf.name)

    # Copy clean model weights
    clean_model_pt = output_dir / "model.pt"
    if clean_model_pt.exists():
        shutil.copy2(clean_model_pt, release_dir / "model.pt")
    elif (output_dir / "latest.pt").exists():
        # Fallback: export clean weights on the fly
        mgr = CheckpointManager(output_dir)
        mgr.export_inference_model(model, model_cfg, release_dir / "model.pt", precision=train_cfg.precision)

    # Write model config
    model_cfg.to_yaml(release_dir / "model_config.yaml")

    # Add standalone inference test runner inside release folder
    quickstart_code = """# Quickstart Inference for VEYRA-LM
from pathlib import Path
import sys

from veyra.inference.engine import VeyraInferenceEngine

ckpt_path = Path(__file__).parent / "model.pt"
tok_path = Path(__file__).parent / "tokenizer"

if not ckpt_path.exists():
    print(f"Error: {ckpt_path} not found.")
    sys.exit(1)

print(f"Loading VEYRA-LM from {ckpt_path}...")
engine = VeyraInferenceEngine.from_checkpoint(str(ckpt_path), str(tok_path), max_new_tokens=50, temperature=0.8)
prompt = "Once upon a time in a digital realm"
print(f"Prompt: {prompt}")
output = engine.generate(prompt, context=[])
print(f"Generated: {output}")
"""
    (release_dir / "quickstart_inference.py").write_text(quickstart_code, encoding="utf-8")

    # Create lightweight ZIP (ZIP_STORED avoids slow/ineffective deflate on fp16/fp32 tensors).
    model_zip_path = output_base / f"veyra_{args.model}_model.zip"
    with zipfile.ZipFile(model_zip_path, "w", zipfile.ZIP_STORED) as zf:
        for f in release_dir.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=f.relative_to(release_dir))

    model_zip_size_mb = model_zip_path.stat().st_size / (1024 * 1024)
    print(f"\n  [1/2] Lightweight Model Archive Created (Recommended for Download):")
    print(f"        File : {model_zip_path.resolve()}")
    print(f"        Size : {model_zip_size_mb:.2f} MB")

    # 8B. Full Resume Checkpoint Package (Contains latest.pt / best.pt for continuing training)
    latest_pt = output_dir / "latest.pt"
    best_pt = output_dir / "best.pt"
    if latest_pt.exists():
        # Rolling step_*.pt files are redundant once latest.pt is safely written; removing them frees disk (crucial for 350m on Kaggle's 20 GB cap).
        for step_pt in output_dir.glob("step_*.pt"):
            try:
                step_pt.unlink(missing_ok=True)
                (output_dir / f"{step_pt.stem}_meta.json").unlink(missing_ok=True)
            except OSError:
                pass

    resume_zip_path = output_base / f"veyra_{args.model}_resume_checkpoint.zip"
    resume_zip_size_mb = 0.0
    resume_zip_created = False
    if args.resume_zip_mode == "none":
        print("\n  [2/2] Skipping resume zip archive (--resume-zip-mode none); raw checkpoints stay in output dir.")
    else:
        to_zip_bytes = (latest_pt.stat().st_size if latest_pt.exists() else 0) + (
            best_pt.stat().st_size if (args.resume_zip_mode == "full" and best_pt.exists()) else 0
        )
        free_bytes = shutil.disk_usage(output_base).free
        needed_bytes = to_zip_bytes + 512 * 1024 * 1024
        if free_bytes < needed_bytes:
            print(
                f"\n  [2/2] [WARN] Skipping {resume_zip_path.name} to avoid disk-full "
                f"(need ~{needed_bytes / (1024**3):.2f} GB, have {free_bytes / (1024**3):.2f} GB free)."
            )
            print(f"        Raw checkpoint is already safe at: {latest_pt.resolve()}")
        else:
            try:
                with zipfile.ZipFile(resume_zip_path, "w", zipfile.ZIP_STORED) as zf:
                    if latest_pt.exists():
                        zf.write(latest_pt, arcname="checkpoints/latest.pt")
                    if args.resume_zip_mode == "full" and best_pt.exists():
                        zf.write(best_pt, arcname="checkpoints/best.pt")
                    for tf in tok_dir.glob("*"):
                        if tf.is_file():
                            zf.write(tf, arcname=f"tokenizer/{tf.name}")
                    zf.write(release_dir / "model_config.yaml", arcname="model_config.yaml")
                resume_zip_created = True
                resume_zip_size_mb = resume_zip_path.stat().st_size / (1024 * 1024)
                print(f"\n  [2/2] Training Resume Archive Created (mode={args.resume_zip_mode}):")
                print(f"        File : {resume_zip_path.resolve()}")
                print(f"        Size : {resume_zip_size_mb:.2f} MB (Includes optimizer state for resumption)")
            except OSError as exc:
                resume_zip_path.unlink(missing_ok=True)
                print(f"\n  [2/2] [WARN] Could not create {resume_zip_path.name} ({exc}).")
                print(f"        Raw checkpoint is already safe at: {latest_pt.resolve()}")

    # 8C. Optional: Hugging Face Hub Auto-Upload
    hf_repo = args.hf_repo or os.environ.get("HF_REPO")
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if hf_repo:
        print(f"\n  [CLOUD BACKUP] Pushing to Hugging Face Hub: {hf_repo}...")
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            api.create_repo(repo_id=hf_repo, exist_ok=True, private=True)
            api.upload_folder(
                folder_path=str(release_dir),
                repo_id=hf_repo,
                commit_message=f"Upload VEYRA-{args.model} trained checkpoint",
            )
            print(f"  [SUCCESS] Model pushed to: https://huggingface.co/{hf_repo}")
        except Exception as e:
            print(f"  [WARN] Hugging Face push failed: {e}")

    total_elapsed_h = (time.time() - pipeline_start_time) / 3600
    print("\n" + "=" * 70)
    print("  >>> SAFE EXIT: DOWNLOAD THESE ZIP FILES NOW <<<")
    print(f"  Completed at (UTC)   : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} (elapsed {total_elapsed_h:.2f}h)")
    print(f"  1. Lightweight Model : {model_zip_path.name} ({model_zip_size_mb:.2f} MB)")
    if resume_zip_created:
        print(f"  2. Resume Archive    : {resume_zip_path.name} ({resume_zip_size_mb:.2f} MB, mode={args.resume_zip_mode})")
    else:
        print(f"  2. Resume Checkpoints: saved raw under {output_dir} (resume zip skipped)")
    print("  Kaggle Output tab stores these files; download them before closing the session.")
    print("=" * 70 + "\n")

    # 9. Optional: Automated SFT Instruction Tuning (All-Mix)
    if args.run_sft:
        print("\n" + "=" * 70)
        print("  LAUNCHING AUTOMATED SFT INSTRUCTION TUNING (ALL-MIX)")
        print("  (Fine-tuning on OpenHermes + CodeAlpaca + GSM8K)")
        print("=" * 70)
        from scripts.run_sft_pipeline import main as run_sft_main
        base_ckpt_to_use = output_dir / "best.pt" if (output_dir / "best.pt").exists() else output_dir / "latest.pt"
        sft_output_dir = (
            Path("/kaggle/working/checkpoints") / f"veyra_instruct_{args.model}"
            if is_kaggle
            else Path("checkpoints") / f"veyra_instruct_{args.model}"
        )
        sft_cmd = [
            "run_sft_pipeline.py",
            "--base-checkpoint", str(base_ckpt_to_use),
            "--tokenizer", str(tok_dir),
            "--dataset", "all_mix",
            "--steps", str(args.sft_steps),
            "--batch-size", str(args.batch_size or 8),
            "--output-dir", str(sft_output_dir),
        ]
        if args.max_hours:
            remaining_h = max(0.05, args.max_hours - ((time.time() - pipeline_start_time) / 3600))
            sft_cmd.extend(["--max-hours", f"{remaining_h:.3f}"])
        orig_argv = sys.argv
        sys.argv = sft_cmd
        try:
            run_sft_main()
        finally:
            sys.argv = orig_argv


if __name__ == "__main__":
    main()
