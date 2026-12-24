# VEYRA Progress

Version `0.2.0` — consolidated under the canonical `veyra` package with
provider, memory/RAG/feedback, tool-safety, dataset-audit, evaluation and
LoRA/QLoRA scaffolding in place.

See `docs/development_roadmap.md` for phase-by-phase status and the exact
verification steps/limits.

## Environment (verified 2026-12-23 on the development machine)

- Windows 11, Python 3.14.7, CPU-only PyTorch 2.13.0+cpu, CUDA unavailable.
- `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`, `unsloth` are not
  installed locally; real GPU training and Hugging Face model runs have not
  been executed here.
- `pypdf` and `python-docx` are installed locally.
- No remote API credentials are configured; remote-provider tests use an
  injected mock transport.

## What is implemented and offline-verified

- Phase 1 audit: `docs/audit_report.md`; canonical package/version; `zonareth`
  compatibility shim; config validation for all repository YAML configs.
- Provider abstraction/registry with starter, custom local checkpoint,
  Hugging Face, and OpenAI-compatible remote providers (mock-tested).
- SQLite memory migrations, conversation manager, facts/episodic memories,
  knowledge/RAG with citations, feedback approval + PII-scrubbed export.
- AST-safe math, JSON-schema tool validation, timeouts, workspace restrictions,
  permission tiers, audit logging.
- Dataset loading/cleaning/validation/deduplication/leakage-safe splitting,
  token-length analysis, audit manifest; prompt-masked SFT formatting.
- LoRA/QLoRA config validation, adapter metadata/export/manage, guarded
  Unsloth/PEFT/TRL training path with dry-run plan and dependency/GPU checks.
- Custom Transformer trainers with AMP paths, metrics/manifest, resume, best
  checkpoint and clean inference export; checkpoint manager with safe loading.
- Deterministic offline benchmark smoke suite, manifests and comparison.
- Web UI wired through `create_assistant` and `/clear` fixed; notebooks updated
  and regenerated; docs rewritten to match verified behavior.

## Not verified / blocked here

- Real QLoRA/LoRA training and adapter quality (needs CUDA + optional packages).
- Real Hugging Face model download/inference (needs packages + network/GPU).
- Real remote API inference (needs user credentials).
- `tests/test_instruct_checkpoint.py` depends on local ignored checkpoints
  directories; fresh clones will skip/fail those environment-dependent checks.
