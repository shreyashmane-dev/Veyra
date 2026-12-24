# VEYRA Phase 1 Audit Report

Date: 2026-12-23
Audited revision: `b9b3f68` (branch `main`)

This report is based on inspecting the working tree directly. No feature was
assumed to work because documentation mentioned it. The baseline test suite was
executed before any change: **38 tests passed on CPU (Python 3.14.7, PyTorch
2.13.0+cpu, CUDA unavailable)**.

## 1. Repository inventory

- Tracked files: 169.
- Two full Python packages exist: `veyra/` (canonical, actively developed) and
  `zonareth/` (an older copy). 18 Python files differ between them; the rest are
  byte-identical duplicates.
- Duplicate configuration sets: `configs/models/zonareth_*.yaml` and
  `configs/training/pretrain_zonareth_*.yaml` mirror the `veyra_*` files.
- Training entry points:
  - `train_veyra.py` — **placeholder only**, prints a message and exits.
  - `scripts/run_kaggle_pipeline.py` — custom Transformer pretraining runner.
  - `scripts/run_sft_pipeline.py` — custom Transformer SFT runner.
  - `scripts/build_kaggle_master_notebook.py`, `scripts/build_sft_notebook.py`,
    notebooks (4 total, no stored outputs).
- Local artifacts ignored by git (not in source control): `checkpoints/`
  (~450 MB zips plus model dirs), `data/raw`, `data/shards`, `data/tokenizer`.
- `data/tokenizer/` JSON and `data/shards/metadata/stats.json` and
  `data/raw/bootstrap_corpus.txt` **are tracked** in git even though generated
  tokenizer/shards metadata generally should not be. No model weights or
  credentials are tracked.

## 2. Identity and packaging problems

| Finding | Evidence |
| --- | --- |
| Package metadata still says `zonareth-ai` | `pyproject.toml` `name = "zonareth-ai"` |
| Both CLI entry points resolve to the old package | `zonareth = "zonareth.cli.main:main"`, `veyra = "zonareth.cli.main:main"` |
| Core runtime dependencies are missing from `pyproject.toml` | No `dependencies` array at all, while `veyra/cli/main.py` imports `psutil` and `torch` at module import time |
| Root launcher prefers the legacy package | `app.py` imports `zonareth.app` first |
| Banner advertises a false identity/capability | `veyra/app.py` prints `VEYRA GPT-4 (125M Multi-Domain Neural Assistant)` even when the deterministic starter engine is active |
| Legacy naming leaks into scripts | `scripts/run_kaggle_pipeline.py` calls itself "ZONARETH-LM", creates `zonareth_*` output dirs/zips, and writes ZONARETH quickstart code |
| SFT packaging writes a duplicate alias zip | `scripts/run_sft_pipeline.py` copies the result to `zonareth_instruct_125m_model.zip` |
| Docs disagree with scripts | `docs/kaggle_training.md` refers to `veyra_125m_artifacts.zip`; script creates `zonareth_*_model.zip` and `zonareth_*_resume_checkpoint.zip`; guide claims "85.5M parameter" while `veyra_125m.yaml` calculates to **109,529,856** parameters |

## 3. Architecture and code findings

### 3.1 Cognitive core / assistant (`veyra/core/cognitive.py`, `veyra/app.py`)

- No separation between the cognitive engine and the language model provider:
  `CognitiveCore` directly depends on a single `LanguageEngine`.
- No conversation IDs, conversation manager, context-window management, model
  switching/fallback, cancellation, usage or latency logging.
- Hardcoded intents (`greet`, `identity`, `help`, `model`, `tools`, `memory`,
  `status`, `clear`, `teach`, `calculate`) only. Natural phrasing such as
  "Remember that I am learning C++ and prefer explanations in Hinglish" is
  handled as `chat` — it is **not** stored.
- The active engine is selected from a hardcoded path list in
  `veyra/app.py`; the `VeyraInferenceEngine` loads the whole model with no
  registry, capability metadata, or failure reporting. Exceptions are swallowed
  silently (`except Exception: pass`).
- The chat prompt uses custom `<SYSTEM>/<USER>/<ASSISTANT>` tokens that may not
  be in the vocabulary of every tokenizer; injected memory/RAG context is not
  supported.
- `_teach` only parses `<subject> is <object>` and `<subject> means <object>`;
  facts cannot be edited, deleted, de-duplicated, or attributed to a
  conversation.
- The memory intent only lists the last 20 facts; no search/query matching
  against the user's question.

### 3.2 Memory (`veyra/memory/database.py`)

- One `facts` table and one global `messages` table. No conversation IDs, no
  working/episodic/semantic/procedural separation, no timestamps surfaced, no
  confidence/source editing, no provenance, no approval policy, no retention or
  forgetting policy, no contradiction detection.
- `add_fact` inserts duplicates unconditionally.
- `search_facts` is a `LIKE %query%` match; no semantic retrieval or ranking.
- `clear_messages()` wipes every conversation, not one conversation.
- No feedback storage, and no export/sanitisation path for training data.

### 3.3 Tools and safety (`veyra/tools/registry.py`, `veyra/security/permissions.py`)

- Tool parameter JSON schemas are declared but **never validated**; arguments
  are passed straight to `handler(**arguments)`.
- `calculate` uses Python `eval(expression, {"__builtins__": None}, {})`. That
  is not a safe sandbox (attribute traversal via literals/dunder attributes is
  possible). It must be replaced with an AST-based arithmetic evaluator.
- File tools accept arbitrary paths with no workspace root restriction,
  side-effect declaration, timeout, result schema, or call audit log.
- No confirmation flow in the CLI; CAUTION tools simply fail unless a callback
  is supplied, and there is no permission prompt.
- No tool-call error verification or structured result envelope beyond
  `{"status", "result"/"error"}`.

### 3.4 Model providers and checkpoints

- Only one provider path exists (local `VeyraInferenceEngine` + deterministic
  starter). No Hugging Face local provider, no OpenAI-compatible remote
  provider, no registry/unload/capability inspection, no configurable
  precision/quantization metadata.
- `veyra/checkpoints/manager.py` loads checkpoints with `weights_only=False`
  (arbitrary pickle execution risk for untrusted files) and writes metadata,
  but has no model manifest (dataset version, base revision, adapter revision,
  training metrics provenance).
- `CheckpointManager.load_checkpoint` assumes a dict payload before checking,
  and guesses `is_instruct` from the directory name.
- `ModelConfig.normalization` is accepted but ignored: `TransformerBlock`
  always uses `RMSNorm`; `StandardFeedForward` is available only via
  `activation != "swiglu"`.
- `ModelConfig.precision` is not applied anywhere in training or inference.
- `calculate_parameter_count` counts embedding + layers correctly for tied
  weights; actual checkpoint vocab sizes differ from the YAML (checkpoint
  tokenizer uses 796/8192 vocab), so parameter counts vary by run.

### 3.5 Custom Transformer and generation (`veyra/model/*`)

- RoPE, causal masking, GQA and KV cache are implemented and pass the existing
  unit tests (including a strict causality test).
- `GenerationEngine` truncates prompts from the left; greedy, top-k, top-p and
  repetition penalty are implemented.
- A subtle risk: `sample_next_token` uses `.squeeze()` assuming a single batch;
  batch > 1 would break sampling.
- No per-sequence seeding, stop-string handling, usage tokens accounting, or
  streaming cancellation.
- No training/cache precision handling or `torch.compile` usage despite config
  switches.

### 3.6 Training (`veyra/training/trainer.py`, `veyra/training/sft.py`)

- **Mixed precision is documented and configured but not implemented.** The
  `precision` setting is never used; there is no `autocast`/`GradScaler`.
- Resume restores weights/optimizer/step, but not scheduler/RNG state or data
  position, and does not save RNG state. `best_val_loss` is restored from a
  checkpoint's `loss` field (training/step loss), not validation loss.
- No JSONL metrics log, no gradient-norm logging, no run manifest, no explicit
  token accounting in evaluation (batches weighted equally).
- `Trainer.evaluate` mutates mode to train again; if `max_steps == 0`,
  `step_loss` is referenced before assignment at final save.
- `SFTTrainer`:
  - silently skips NaN/loss-less batches (`continue`) and still steps;
  - has no validation loop, no early stopping, no best checkpoint, no resume;
  - `batch_size = min(batch_size, len(train_dataset))` can fail/divide by zero
    for an empty dataset;
  - no mixed precision, no metrics log;
  - no guard against examples where the entire label sequence is `-100`.

### 3.7 Tokenizer (`veyra/tokenizer/bpe.py`)

- Byte-level BPE round-trips arbitrary Unicode and passes existing tests.
- No chat template helper and no explicit role-order validation helper.
- No tokenizer-model compatibility manifest (vocab size mismatch can only be
  discovered by model load failure).
- `load()` does not validate schema/version or vocabulary consistency.
- Training has no deterministic seed/RNG issue (selection is deterministic),
  but performance is O(pair update) and limits vocab training on large corpora.
- Tracked tokenizer JSON was generated from a previous corpus; it is not
  documented as derived/untracked.

### 3.8 Dataset pipeline and SFT data

- `DatasetMixConfig` declares `train_ratio` and `test_ratio`, but
  `DatasetPipeline.process_and_shard` only uses `val_ratio`: **train/test ratios
  are silently ignored**, there is no test split.
- `DatasetSourceConfig.min_chars`, `max_chars`, `filter_duplicates`, and
  `sampling_weight` are accepted by config but ignored by the pipeline (the
  global cleaner defaults are used for every source and weights are stored but
  never applied).
- No PII filtering, no post-split leakage control (packing is done before the
  split, which is acceptable for contiguous chunks, but no document-level
  hashing/provenance exists in metadata), no audit report/preview command.
- `scripts/run_sft_pipeline.py`:
  - appends `foundational_anchors * 30` (540 near-duplicate records) on top of
    the streamed data;
  - its exception fallback is `[... 9 handcrafted examples ...] * 60` (540
    duplicated examples) — exactly the anti-pattern that produces memorization
    rather than instruction following;
  - no dataset provenance/license split; no validation.
- `scripts/run_kaggle_pipeline.py`:
  - if dataset streaming and HTTP download both fail, it silently creates
    `augmented_corpus.txt` as `(bootstrap_corpus + "\n\n") * 60`. The cleaner
    deduplicates the repeated paragraphs, leaving a tiny handcrafted corpus and
    possibly a degenerate one-chunk dataset while printing normal-looking
    progress. Failures must be explicit, not synthetic.
  - `recipe` list contains stale names `zonareth_mix` / `veyra_mix`.
  - default `--output-dir` naming is `zonareth_*`; the release quickstart
    script imports `zonareth.*` and calls the engine with the wrong signature
    (`engine.generate(prompt, max_new_tokens=...)`).
- `InstructionDataIngester`:
  - `gsm8k` branch calls `re.sub(...)` while `re` is **not imported** →
    `NameError` for every GSM8K item.
  - no license/provenance metadata attached to samples;
  - OpenHermes conversion assumes `conversations[0]` is the user and
    `conversations[1]` is the assistant without checking roles, and drops
    multi-turn context;
  - no dedup, min length, empty/response validation, or PII scrub.
- `run_sft_pipeline.py` defaults to `/kaggle/working/...` output paths even
  outside Kaggle (on Windows this becomes a drive-relative absolute path), and
  will silently initialize a **randomly initialized 125M model** if no base
  checkpoint is found and then call the result "VEYRA-INSTRUCT". That must be
  an explicit error unless the user opts in.

### 3.9 Evaluation

- `veyra/evaluation/evaluator.py` only computes loss/perplexity and generates
  completions for arbitrary prompts. There is **no benchmark suite**, no
  deterministic checks, no category metrics (instruction following, QA, code,
  math, multi-turn, memory, RAG, tools, hallucination), no latency/resource
  tracking, no model/version manifest in results, and no before/after compare.
- Empty datasets return `{"loss": 0.0, "perplexity": 1.0}` which looks like a
  perfect score instead of an error/empty marker.

### 3.10 LoRA / QLoRA / adapters

- **Not implemented at all** in source: no transformers/PEFT/Unsloth/TRL/QLoRA
  integration, no adapter manager, no metadata/versioning, no CLI commands.
- `configs/finetuning/` does not exist.

### 3.11 CLI and UX

- Only `system`, `model info`, `tokenizer`, `dataset process`, `train --config`,
  `checkpoint list|inspect`, `generate` exist. Missing required commands:
  `status`, `models`, `memory`, `knowledge`, `train prepare|lora|qlora|sft`,
  `evaluate`, `adapter list|inspect|load|unload|export`, `config validate`.
- `tokenizer stats` is in argparse choices but has no handler (silently does
  nothing).
- `model info` ignores its positional argument.
- No `--version`, no JSON output, no permission prompt for tool confirmation.

### 3.12 Tests and docs

- Baseline: 38 tests pass, but:
  - `tests/test_instruct_checkpoint.py` depends on untracked local
    `checkpoints/` directories; a fresh clone/CI will fail 3 tests.
  - No tests for providers, chat template/validation, memory CRUD/search/
    deletion, retrieval, tool schema validation/permission enforcement, CLI,
    dataset audit/splits, adapter metadata, benchmark metrics, fallback, or
    training resume.
- Docs: `README.md` describes only the old 0.1 terminal starter and omits the
  model/training/evaluation stack; `docs/architecture.md` and
  `docs/kaggle_training.md` contain unverified/contradictory claims (e.g.
  "mixed precision" not implemented, wrong parameter counts, wrong zip names).

## 4. Phase plan

| Phase | Scope | Status after this work |
| --- | --- | --- |
| 1 | Audit, identity, package consolidation, config validation | See [development_roadmap.md](development_roadmap.md) |
| 2 | Model provider system and inference reliability | Implemented offline/mocked; remote requires credentials |
| 3 | Four-level memory, conversation manager, knowledge retrieval, feedback | Implemented with SQLite (+ FTS/optional FAISS-ready fallback) |
| 4 | LoRA/QLoRA configs, adapter manager, training backend guards, CLI | Implemented; real training requires GPU + optional packages |
| 5 | Dataset audit/validation/splits, SFT chat format, benchmarks, evaluation | Implemented and tested on CPU |
| 6 | Custom Transformer training improvements (AMP, resume, metrics) | Implemented on CPU smoke tests; GPU paths unverified here |
| 7 | Tools validation/safety, feedback/export, production hygiene | Implemented and tested; no claim of production deployment |

## 5. Known environment limits (stated explicitly, not fabricated)

- This machine: Windows 11, 16 GB RAM, no CUDA (`torch.cuda.is_available()` is
  `False`, CPU-only PyTorch 2.13.0+cpu). At audit time, `transformers`, `peft`,
  `trl`, `bitsandbytes`, `datasets`, `unsloth`, `faiss` and `mlflow` were not
  present. Follow-up verification found `pypdf` and `python-docx` installed,
  so PDF/DOCX ingestion code is present with those optional extras; no live
  PDF/DOCX corpus test was claimed in the baseline run.
- Therefore no real QLoRA training run, no Hugging Face model download, no GPU
  benchmark, and no evaluation metric from a real trained model is claimed.
  All new provider/finetuning/benchmark tests are mock-based or use tiny local
  tensors/databases and run offline.
- External API providers require user-supplied API keys and endpoints via
  environment/config; no keys are hardcoded and no live API call was made.
