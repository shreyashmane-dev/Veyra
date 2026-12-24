# VEYRA System Architecture

VEYRA separates assistant orchestration from model inference, memory,
knowledge retrieval, tools and training. The CLI, terminal app and optional web
UI all use the same assistant/provider stack.

```text
User
  |
  v
Terminal app / CLI / Web UI (`veyra.app`, `veyra.cli`, `veyra.web_ui`)
  |
  v
AssistantEngine (`veyra.assistant.engine`)
  |-- Planner (intent routing: commands, memory, teach, math, RAG, tools, chat)
  |-- ContextBuilder (system prompt + memory/RAG context + history window)
  |-- SafetyManager (prompt-injection/secret checks, PII redaction)
  |
  +--> ProviderRegistry -> ModelProvider
  |      |-- StarterProvider (deterministic fallback)
  |      |-- VeyraLocalProvider (custom VEYRA-LM / VEYRA-Instruct checkpoint)
  |      |-- HuggingFaceProvider (optional Transformers model)
  |      `-- OpenAICompatibleProvider (remote/ollama via urllib)
  |
  +--> MemoryManager / ConversationManager (SQLite: facts, memories, messages, feedback)
  +--> RetrievalEngine (SQLite FTS5/lexical chunk search with citations)
  +--> ToolRegistry + SecurityGuard (schema validation, permissions, timeouts, audit log)
  `--> FeedbackManager (unrated/approved corrections, PII-scrubbed export)
```

## Components

1. **Assistant orchestration** (`veyra/assistant/`): `Planner` detects commands
   and structured intents; `ContextBuilder` assembles bounded conversation
   context plus retrieved memory/knowledge; `AssistantEngine` executes the turn,
   records messages/metadata, supports streaming callbacks, provider fallback,
   and exposes conversation switching. `veyra.core.cognitive.CognitiveCore` is a
   backward-compatible subclass.
2. **Providers** (`veyra/providers/`): a uniform `ModelProvider` interface with
   model metadata (`ModelInfo`), lazy load/unload and `GenerationResult`.
   `ModelRegistry` reads `configs/providers.yaml`, expands `${VAR:-default}`
   environment placeholders, validates duplicate ids, resolves `provider: auto`
   deterministically, and tracks the active model. No API keys are hardcoded.
3. **Memory and conversations** (`veyra/memory/`, `veyra/conversation/`):
   SQLite with automatic migrations for legacy databases. Stores conversations,
   messages, semantic facts with source/confidence/status/superseding, episodic
   memories, and feedback. Context windows bound message count and characters.
4. **Knowledge/RAG** (`veyra/knowledge/`): deterministic chunking with metadata
   and document hashes; ingestion supports TXT/Markdown/code plus optional
   PDF/DOCX extras; SQLite FTS5 with lexical fallback; search returns
   `[n]` citations and honest "insufficient context" behavior.
5. **Tools and security** (`veyra/tools/`, `veyra/security/`): tools declare
   JSON schemas, permission level, timeout and side-effect metadata. Arguments
   are validated before execution; arithmetic uses an AST evaluator; optional
   workspace root confines file tools; audit records redact sensitive arguments.
   `SafetyManager` identifies risky prompts and redacts common PII.
6. **Feedback** (`veyra/feedback/`): corrections can capture the prior
   user/assistant turn, remain unapproved by default, and are exported only
   after explicit approval with PII scrubbing.
7. **Model/training tracks**:
   - **VEYRA-LM** (`veyra/model/`, `veyra/tokenizer/`, `veyra/training/`): custom
     decoder-only Transformer, byte-level BPE tokenizer, pretraining and SFT
     trainers with checkpointing, metrics, optional AMP and resume.
   - **VEYRA-Adapter** (`veyra/finetuning/`): LoRA/QLoRA config validation,
     adapter package metadata/export, and a guarded Unsloth/PEFT/TRL training
     path for CUDA environments.
8. **Evaluation** (`veyra/evaluation/`): loss/perplexity evaluator returns
   explicit empty/None results for empty data, and a deterministic benchmark
   runner writes manifests/results and supports before/after comparison.
9. **Config** (`veyra/config/`): dataclass/YAML configs and a static
   `ConfigValidator` used by `veyra config validate`.

## Compatibility

`zonareth/` contains only a compatibility shim mapping `zonareth.*` imports to
`veyra.*`; legacy checkpoint discovery in `zonareth.app` keeps old local paths
readable. New code and configs use `veyra` and `VEYRA-*` names only.
