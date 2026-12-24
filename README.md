# VEYRA

VEYRA is a local-first personal AI assistant project. It combines a terminal/CLI
assistant, persistent SQLite memory and knowledge retrieval, safe local tools,
and two separate model tracks:

- **VEYRA-LM** — the project's own decoder-only Transformer implemented from
  scratch in PyTorch (RoPE, RMSNorm, SwiGLU, GQA, KV cache).
- **VEYRA-Instruct** — VEYRA-LM fine-tuned with the in-repo supervised SFT trainer.
- **VEYRA-Adapter** — LoRA/QLoRA adapters trained on a small pretrained
  instruction model (default config: Qwen2.5-0.5B-Instruct) via a single
  Unsloth + PEFT + TRL + bitsandbytes path.

Version: `0.2.0`. The canonical import package is `veyra`; `zonareth` is kept
only as a compatibility shim for older scripts.

Nothing here claims GPT-4 parity. If no trained checkpoint or remote model is
configured, the assistant uses a deterministic offline fallback and labels it
as such.

## Quick start

```bash
# from the repository root
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m veyra
```

On Windows you can also run `run_ai.bat`; for the optional local web UI run
`run_web_ui.bat` or `python -m veyra.web_ui`.

## Assistant commands

Inside the assistant:

```text
/help                 list commands
/status               show memory/tool/model state
/model                show the active provider
/memory [query]       list or search stored facts/memories
/teach <fact>         explicitly teach a fact
/tools                list tools
/conversations        list conversations
/new [title]          start a new conversation
/switch <id>          switch conversations
/clear                clear current conversation messages
/feedback <text>      save a correction (not exported unless approved)
/quit                 exit
```

The assistant also understands natural-language requests such as
`remember that my favorite color is blue`, `recall favorite color`,
`forget favorite color`, `calculate 2 + 3 * 4`, and RAG questions answered
from ingested local documents.

## CLI overview

Use `python -m veyra.cli.main <command>` (or the installed `veyra` command):

| Command | Purpose |
| --- | --- |
| `system` | Hardware, RAM, disk, CUDA and target-size diagnostic |
| `status [--json] [--home DIR]` | Runtime/dependency/model/memory status |
| `models list\|inspect\|load [--config FILE] [--json]` | Provider registry operations |
| `memory list\|search\|delete [--db FILE]` | Inspect or remove SQLite memories |
| `knowledge ingest\|search\|list\|delete [--db FILE]` | Local RAG with citations |
| `dataset process` / `dataset audit <file>` | Shard pretraining data / audit SFT data |
| `train pretrain\|prepare\|sft\|lora\|qlora` | Training entry points |
| `train qlora --dry-run` | Show plan and missing requirements without training |
| `adapter list\|inspect\|load\|unload\|export` | Manage adapter packages |
| `checkpoint list\|inspect` | Inspect versioned custom checkpoints |
| `generate --checkpoint ... --tokenizer ... --prompt ...` | Generate with VEYRA-LM |
| `evaluate --suite smoke\|full [--json]` | Deterministic offline benchmarks |
| `config validate [paths...]` | Validate repository/YAML configs |

Examples:

```bash
python -m veyra.cli.main status --json
python -m veyra.cli.main knowledge ingest docs/
python -m veyra.cli.main knowledge search "release checklist"
python -m veyra.cli.main dataset audit data/raw/sft.jsonl --output data/processed/audit
python -m veyra.cli.main train qlora --dry-run
python -m veyra.cli.main evaluate --suite smoke --json
```

## Model providers

`configs/providers.yaml` defines the provider registry. Provider `auto`
selection is deterministic: `checkpoint` -> local `veyra_local`, `base_url` ->
OpenAI-compatible remote, `model` -> Hugging Face Transformers, otherwise
`starter`.

Supported providers:

1. `starter` — deterministic offline memory-search fallback.
2. `veyra_local` — custom VEYRA-LM / VEYRA-Instruct checkpoints.
3. `huggingface` — optional local Transformers model (requires `[finetune]`).
4. `openai_compatible` — remote HTTP endpoint via standard-library `urllib`;
   API keys are read only from the environment variable named by
   `api_key_env` (for example `VEYRA_API_KEY`) and are never stored in config.
   `remote-ollama` shows a local OpenAI-compatible Ollama endpoint with no key.

Environment overrides: `VEYRA_PROVIDERS_CONFIG`, `VEYRA_MODEL_ID`,
`VEYRA_API_KEY`, `VEYRA_API_BASE_URL`, `VEYRA_REMOTE_MODEL`,
`VEYRA_OLLAMA_MODEL`.

## Memory, knowledge and feedback

- **Memory/conversations:** SQLite tables for conversations, messages, facts,
  episodic/semantic memories and feedback. Includes schema migration, fact
  deduplication, contradiction superseding, context windows and deletion.
- **Knowledge/RAG:** SQLite FTS5 index with deterministic chunking and lexical
  fallback. Ingest TXT, Markdown, source code, and optionally PDF/DOCX through
  `pypdf` / `python-docx` (`pip install -e ".[documents]"`). Search results
  include document/chunk citations.
- **Feedback:** corrections are stored unapproved by default; only explicitly
  approved corrections are exported for training, with email/phone-like PII
  scrubbed.

## Tools and safety

`veyra/tools/registry.py` provides JSON-schema validation for tool arguments,
AST-based arithmetic evaluation (`safe_eval_math`; no `eval`), per-tool
timeouts, workspace-root path restrictions, tiered permissions (`SAFE`,
`CAUTION`, `DANGEROUS`), and a JSONL audit log with redacted arguments.
`SafetyManager` checks for prompt-injection/secret-exfiltration patterns and
redacts common PII.

## Data and training

### Dataset audit and preparation

`DatasetAuditor` loads JSONL/JSON/CSV/TXT (or Hugging Face datasets when the
`datasets` extra is installed), validates records, optionally scrubs PII,
deduplicates exact/near-duplicate text, splits train/val/test with no group
leakage, analyzes token lengths, and writes `manifest.json` with provenance.
`DatasetPipeline` shards tokenized pretraining data into train/val/test splits
and applies per-source cleaner filters.

### Custom Transformer track (VEYRA-LM / VEYRA-Instruct)

```bash
# Diagnose hardware and validate configs
python -m veyra.cli.main system
python -m veyra.cli.main config validate

# Prepare SFT data and audit it
python -m veyra.cli.main train prepare --source data/raw/sft.jsonl --output data/processed/sft

# Custom pretraining (requires dataset shards; see docs/training.md)
python -m veyra.cli.main train pretrain --config configs/training/pretrain_tiny.yaml

# Custom SFT from a pretrained checkpoint
python -m veyra.cli.main train sft --base-checkpoint checkpoints/veyra_125m/model.pt --data data/processed/sft
```

Training configs are YAML-driven (`configs/models/*.yaml`,
`configs/training/*.yaml`). The trainers write `metrics.jsonl`, `manifest.json`,
rolling checkpoints, `latest.pt`/`best.pt` (when validation is present) and a
clean inference `model.pt` export where supported.

### LoRA / QLoRA track (VEYRA-Adapter)

Configs live in `configs/finetuning/` with defaults `rank: 16`, `alpha: 32`,
QLoRA 4-bit NF4. Check the live environment and planned run without training:

```bash
python -m veyra.cli.main train qlora --dry-run
python -m veyra.cli.main adapter list
```

Actual training requires the optional `finetune` stack (`transformers`, `peft`,
`trl`, `bitsandbytes`, `datasets`, `accelerate`, `unsloth`) and a CUDA GPU. The
code uses a single training path: Unsloth `FastLanguageModel` + TRL
`SFTTrainer`. On CPU-only machines the command reports the missing packages and
refuses to start.

## Evaluation

`veyra evaluate --suite smoke` runs a deterministic offline smoke suite across
categories (instruction following, QA/code/math-style checks, memory retrieval,
RAG accuracy, tool calling, refusal/safety, and so on), writes per-case results
and a manifest, and supports before/after comparison with
`--compare-before <dir>`. `validation_loss` is stored as `null` unless a real
validation loss is supplied; no fabricated metric is emitted.

## Tests

```bash
python -m pytest -q
python -m compileall -q veyra zonareth
```

The test suite is offline. Some existing tests (`tests/test_instruct_checkpoint.py`)
require locally present ignored checkpoint directories under `checkpoints/`.

## Repository layout

```text
veyra/
  assistant/      orchestration (planner, context, engine)
  providers/      provider abstraction and registry
  memory/         SQLite database and memory manager
  conversation/   conversation manager/context windows
  knowledge/      local RAG ingestion/search
  feedback/       corrections, approvals, PII-scrubbed export
  tools/          validated tool registry and safe math
  security/       permissions, safety inspection/redaction
  data/           dataset loaders, cleaner, pipeline, audit, SFT formatting
  finetuning/     LoRA/QLoRA configs, adapter manager, guarded trainer
  evaluation/     benchmark runner, manifests, compare, loss evaluator
  training/       custom Transformer pretraining and SFT trainers
  checkpoints/    atomic versioned checkpoint manager
  model/          VEYRA-LM architecture and generation
  tokenizer/      byte-level BPE tokenizer
  config/         model/dataset/training configs and YAML validation
  cli/            command-line interface
  web_ui.py       optional local web interface
configs/          providers, model, training, dataset and finetuning YAML
scripts/          Kaggle/Colab pipeline and notebook builders
docs/             audit report, architecture, model/training/tokenizer docs
zonareth/         compatibility shim only
```

## Current environment limits (explicit)

Verified on the development machine: Windows 11, 16 GB RAM, Python 3.14.7,
CPU-only PyTorch (`torch.cuda.is_available() == False`), no CUDA GPU.
`transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`, `unsloth` are not
installed there. Consequently:

- **Not verified here:** real QLoRA/LoRA training, Hugging Face base-model
  download/inference, GPU training throughput, and GPU-specific trainer paths.
  These require a CUDA environment (for example Kaggle/Colab or a local NVIDIA
  GPU) and the optional dependencies.
- **Not verified here:** live remote OpenAI-compatible API calls, which require
  user-supplied credentials in environment variables.
- **Verified here:** CPU-only custom Transformer training/checkpoint smoke work,
  SQLite memory/RAG/feedback, tool safety/validation, dataset audit, adapter
  metadata/export, benchmark smoke suite, provider registry with mock transport,
  and offline CLI flows.

See `docs/audit_report.md` for the original baseline audit and
`docs/development_roadmap.md` for phase status.
