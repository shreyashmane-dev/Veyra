# VEYRA Development Roadmap and Phase Status

Baseline: commit `b9b3f68` (38 tests passed before changes). The canonical
package is `veyra`; `zonareth` remains only as a compatibility shim.

| Phase | Scope | Status | Evidence / limits |
| --- | --- | --- | --- |
| 1 | Audit, package identity, config validation | Implemented | `docs/audit_report.md`; `pyproject.toml` version 0.2.0; `veyra config validate` passes all 14 repo configs; legacy duplicate modules/configs removed; offline tests pass. |
| 2 | Provider abstraction and registry | Implemented offline | `veyra/providers/*`, `configs/providers.yaml`; env placeholder expansion and deterministic `auto` resolution; mock remote transport tests (`tests/test_providers.py`). Live remote calls require credentials; Hugging Face provider requires optional packages. |
| 3 | Memory, conversations, knowledge/RAG, feedback | Implemented offline | SQLite migrations, conversation manager, memory manager, FTS5/lexical retrieval with citations, feedback approval + PII scrub. Covered by `tests/test_memory_knowledge.py` and assistant tests. |
| 4 | LoRA/QLoRA configs, adapters, guarded training path | Implemented offline; real training blocked | `configs/finetuning/`, `veyra/finetuning/*`, `adapter` CLI. `train qlora --dry-run` and guards tested. Real training requires CUDA GPU + `unsloth/transformers/peft/trl/bitsandbytes/datasets/accelerate`, unavailable on this machine. |
| 5 | Dataset audit/splits, SFT masking, benchmarks | Implemented offline | `veyra/data/dataset_pipeline.py`, `veyra/evaluation/*`, `dataset audit`, `train prepare`, `evaluate --suite smoke`; covered by `tests/test_data_finetuning.py` and `tests/test_assistant_eval.py`. |
| 6 | Custom Transformer training improvements | Implemented; CPU-verified | `veyra/training/trainer.py`, `sft.py`, `checkpoints/manager.py`: AMP paths, metrics/manifest, resume, best checkpoint, safe loading. GPU training path unverified here (no CUDA). |
| 7 | Tool security, web UI, scripts/notebooks/docs hygiene | Implemented | AST math, schema validation, timeouts, workspace root, redacted audit log, SafetyManager (`tests/test_tools_security.py`). Web UI uses `create_assistant`; scripts/notebooks/docs updated to VEYRA naming and honest limits. |

## Explicit environment limits

- Windows 11, 16 GB RAM, Python 3.14.7, PyTorch 2.13.0+cpu, no CUDA.
- `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`, `unsloth`, `faiss`
  are not installed. `pypdf` and `python-docx` are installed.
- No live remote API calls were made; no API keys are stored in the repo.
- Existing `tests/test_instruct_checkpoint.py` relies on local ignored
  `checkpoints/` artifacts and is environment-dependent on a fresh clone.

## Verification commands

```bash
python -m compileall -q veyra zonareth
python -m pytest -q
python -m veyra.cli.main config validate
python -m veyra.cli.main train qlora --dry-run
python -m veyra.cli.main evaluate --suite smoke --json
```

## Next milestone plan (proper execution order)

### Step 1 — Offline hardening (complete)
- Web UI integration test (`tests/test_web_ui.py`) covers `/api/info`,
  `/api/chat` SSE completion, `/api/clear`, and empty-message rejection.
- Checkpoint-artifact tests skip explicitly on fresh clones instead of failing.
- Keep all offline tests passing before any GPU work.

### Step 2 — GPU environment validation (requires CUDA)
- On Kaggle/Colab or a local NVIDIA machine, create a fresh environment and run
  `pip install -e ".[finetune,data]"`.
- Run `python -m veyra.cli.main system` and `train qlora --dry-run`; record the
  actual dependency versions, GPU name and VRAM in the run notes.
- Run the custom-track tiny smoke test first:
  `python scripts/run_kaggle_pipeline.py --model tiny --steps 100 --batch-size 8 --recipe none --max-hours 1`.
- Verify produced checkpoints with `checkpoint inspect`, `generate`, and
  `evaluate --suite smoke`. Do not treat a run as successful without its
  `metrics.jsonl` and `manifest.json`.

### Step 3 — Real LoRA/QLoRA run (requires CUDA + optional packages)
- Prepare/audit a licensed instruction dataset with `dataset audit` /
  `train prepare`.
- Run a short QLoRA job from `configs/finetuning/qlora_qwen_0.5b.yaml`
  (start with a small step count), confirm adapter artifacts, and inspect the
  adapter via `adapter inspect`/`adapter export`.
- Only after the smoke run succeeds, scale steps/data and compare base vs
  adapter with `evaluate --suite smoke --compare-before ...` plus a held-out
  validation loss where available.

### Step 4 — Real remote-provider check (requires credentials)
- Export provider credentials via environment variables only (for example
  `VEYRA_API_KEY`, `VEYRA_API_BASE_URL`, `VEYRA_REMOTE_MODEL`).
- Verify `models inspect` reports the provider available, run one live turn,
  and ensure no key is echoed into logs or committed files.

### Step 5 — Release hygiene
- Confirm `git status` excludes checkpoints, adapters, optimizer states,
  datasets, `.env` files and API keys.
- Review `README.md`, `docs/audit_report.md`, and this roadmap against actual
  run evidence; keep any unverified claim explicitly labeled as unverified.
- Commit/tag only after offline tests and at least the Step 2 GPU smoke run
  have passed on a real CUDA environment.
