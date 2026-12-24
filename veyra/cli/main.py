from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import sys

import psutil
import torch

from .. import __version__
from ..checkpoints.manager import CheckpointManager
from ..config.dataset_config import DatasetMixConfig
from ..config.model_config import ModelConfig
from ..config.training_config import TrainingConfig
from ..config.validation import ConfigValidator
from ..data.pipeline import DatasetPipeline, ShardedTokenDataset
from ..evaluation.benchmarks import EvaluationManager, BenchmarkRunner
from ..evaluation.evaluator import ModelEvaluator
from ..inference.engine import VeyraInferenceEngine
from ..model.generation import GenerationEngine
from ..model.model import VeyraLM
from ..tokenizer.bpe import VeyraTokenizer
from ..training.trainer import Trainer


def _home_dir() -> Path:
    return Path.home() / ".veyra"


def _load_registry(args: argparse.Namespace, memory: object | None = None):
    from ..providers.registry import ModelRegistry

    if getattr(args, "config", None):
        return ModelRegistry.from_config(args.config, memory=memory)
    if memory is None:
        from ..memory.database import MemoryDB
        from ..app import get_model_registry

        home = _home_dir()
        home.mkdir(parents=True, exist_ok=True)
        with MemoryDB(home / "memory.db") as db:
            registry = get_model_registry(db)
            # Keep starter spec available; model loading for starter happens lazily.
            return registry
    from ..app import get_model_registry

    return get_model_registry(memory)


def cmd_system(_args: argparse.Namespace) -> None:
    """Displays hardware details and model scale recommendations."""
    print("\n" + "=" * 60)
    print("  VEYRA SYSTEM & HARDWARE DIAGNOSTIC")
    print("=" * 60)
    print(f"  OS               : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  Python           : {platform.python_version()}")
    print(f"  PyTorch          : {torch.__version__}")
    cpu_count = psutil.cpu_count(logical=True)
    ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    ram_avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    print(f"  CPU Logical Cores: {cpu_count}")
    print(f"  RAM Total / Free : {ram_gb:.1f} GB / {ram_avail_gb:.1f} GB")
    disk = shutil.disk_usage(".")
    print(f"  Disk Free        : {disk.free / (1024 ** 3):.1f} GB")
    cuda_avail = torch.cuda.is_available()
    print(f"  CUDA Available   : {cuda_avail}")
    if cuda_avail:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}           : {props.name} ({props.total_memory / (1024 ** 3):.1f} GB VRAM)")
    print("\n  Recommended Model Targets:")
    if cuda_avail and torch.cuda.get_device_properties(0).total_memory >= 16 * (1024**3):
        print("  [Optimal] VEYRA-1B / QLoRA 1.5B+ (GPU)")
    elif cuda_avail and torch.cuda.get_device_properties(0).total_memory >= 8 * (1024**3):
        print("  [Optimal] VEYRA-350M / QLoRA 0.5B-1.5B (GPU)")
    elif cuda_avail:
        print("  [Optimal] VEYRA-125M / QLoRA 0.5B (GPU)")
    elif ram_avail_gb >= 16:
        print("  [Optimal] VEYRA-125M inference/tiny CPU training; use external GPU for QLoRA")
    else:
        print("  [Optimal] VEYRA-TINY (Development & Fast CPU Testing)")
    print("=" * 60 + "\n")


def cmd_status(args: argparse.Namespace) -> None:
    from ..knowledge.retrieval import RetrievalEngine
    from ..memory.database import MemoryDB
    from ..providers.registry import ModelRegistry
    from ..finetuning.adapters import AdapterManager

    home = Path(args.home).expanduser() if getattr(args, "home", None) else _home_dir()
    home.mkdir(parents=True, exist_ok=True)
    status: dict[str, object] = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "dependencies": ModelRegistry.dependency_report(),
        "home": str(home),
    }
    with MemoryDB(home / "memory.db") as db:
        status["memory"] = db.stats()
    with RetrievalEngine(home / "knowledge.db") as retrieval:
        status["knowledge"] = retrieval.stats()
    adapters = AdapterManager(home / "adapters").list_adapters()
    status["adapters"] = [a.get("id") for a in adapters]

    # Provider availability without loading weights/network.
    from ..app import get_model_registry
    with MemoryDB(home / "memory.db") as db:
        registry = get_model_registry(db)
    status["models"] = [
        {"id": info.id, "provider": info.provider, "available": info.available, "reason": info.reason}
        for info in registry.list_models()
    ]
    if getattr(args, "json", False):
        print(json.dumps(status, indent=2, default=str))
        return
    print(f"VEYRA {status['version']} status")
    print(f"  Platform : {status['platform']}")
    print(f"  Python   : {status['python']} | PyTorch {status['torch']} | CUDA: {status['cuda_available']}")
    print(f"  Home     : {status['home']}")
    print(f"  Memory   : {status['memory']}")
    print(f"  Knowledge: {status['knowledge']}")
    print(f"  Adapters : {status['adapters'] or 'none'}")
    print("  Dependencies:")
    for name, present in status["dependencies"].items():
        print(f"    - {name}: {'installed' if present else 'missing'}")
    print("  Models:")
    for info in registry.list_models():
        mark = "available" if info.available else "unavailable"
        print(f"    - {info.id} [{info.provider}] ({mark}): {info.reason}")


def cmd_models(args: argparse.Namespace) -> None:
    from ..app import get_model_registry
    from ..memory.database import MemoryDB

    home = _home_dir()
    home.mkdir(parents=True, exist_ok=True)
    with MemoryDB(home / "memory.db") as memory:
        registry = _load_registry(args, memory) if getattr(args, "config", None) else get_model_registry(memory)
        action = args.models_action
        if action == "list":
            infos = [info.to_dict() for info in registry.list_models()]
            if args.json:
                print(json.dumps(infos, indent=2))
                return
            for info in infos:
                status = "available" if info["available"] else "unavailable"
                print(f"{info['id']:<28} provider={info['provider']:<18} kind={info['kind']:<8} {status}")
                if info.get("reason"):
                    print(f"    {info['reason']}")
        elif action == "inspect":
            record = registry.inspect_model(args.model_id)
            print(json.dumps(record, indent=2, default=str))
        elif action == "load":
            try:
                provider = registry.load(args.model_id)
                print(f"Loaded model '{args.model_id}' ({provider.info().name})")
                print(json.dumps(provider.info().to_dict(), indent=2))
            except Exception as exc:
                print(f"Could not load model '{args.model_id}': {exc}")
                sys.exit(1)


def cmd_memory(args: argparse.Namespace) -> None:
    from ..memory.database import MemoryDB
    from ..memory.manager import MemoryManager

    db_path = Path(args.db).expanduser() if getattr(args, "db", None) else _home_dir() / "memory.db"
    action = args.memory_action
    with MemoryDB(db_path) as db:
        manager = MemoryManager(db)
        if action == "list":
            facts = manager.list_facts(limit=args.limit)
            memories = manager.list_memories(limit=args.limit)
            if not facts and not memories:
                print("No stored memories.")
                return
            for fact in facts:
                print(f"fact#{fact['id']} [{fact.get('kind', 'semantic')}] {fact['subject']} {fact['predicate']} {fact['object']} (source={fact.get('source')}, confidence={fact.get('confidence')})")
            for mem in memories:
                print(f"mem#{mem['id']} [{mem['kind']}] {mem['content']} (source={mem.get('source')})")
        elif action == "search":
            if not args.query:
                print("Error: memory search requires a query")
                sys.exit(1)
            records = manager.search(args.query, limit=args.limit)
            if not records:
                print("No matching memories.")
                return
            for rec in records:
                print(f"[{rec.scope}#{rec.id}] score={rec.score:.2f} confidence={rec.confidence:.2f} {rec.content}")
        elif action == "delete":
            # `memory delete <id>` arrives as the positional `query` argument.
            target = getattr(args, "target", None) or args.query
            if not target:
                print("Error: memory delete requires an id")
                sys.exit(1)
            try:
                ident = int(target)
            except ValueError:
                print("Error: memory id must be an integer")
                sys.exit(1)
            removed = int(db.delete_fact(ident)) + int(db.delete_memory(ident))
            print(f"Deleted {removed} record(s) for id {ident}.")


def cmd_knowledge(args: argparse.Namespace) -> None:
    from ..knowledge.retrieval import DocumentIngestionError, RetrievalEngine

    db_path = Path(args.db).expanduser() if getattr(args, "db", None) else _home_dir() / "knowledge.db"
    action = args.knowledge_action
    with RetrievalEngine(db_path) as engine:
        if action == "ingest":
            any_error = False
            for raw in args.paths:
                path = Path(raw)
                try:
                    if path.is_dir():
                        results = engine.ingest_directory(path, glob=args.glob, license=args.license)
                        print(f"Ingested {len(results)} files from directory '{path}'")
                    else:
                        result = engine.ingest_file(path, license=args.license)
                        print(f"{result['action']}: {result['source']} -> {result['chunks']} chunk(s), document #{result['document_id']}")
                except (FileNotFoundError, DocumentIngestionError) as exc:
                    any_error = True
                    print(f"Error ingesting '{raw}': {exc}")
            if any_error:
                sys.exit(1)
        elif action == "search":
            hits = engine.search(args.query, top_k=args.top_k)
            if not hits:
                print("No matching chunks.")
                return
            for i, hit in enumerate(hits, start=1):
                print(f"[{i}] {hit.title} ({hit.source}, chunk {hit.chunk_index}, score {hit.score:.2f})")
                print(f"    {hit.content[:500]}")
        elif action == "list":
            docs = engine.list_documents()
            if not docs:
                print("No knowledge documents.")
                return
            for doc in docs:
                print(f"doc#{doc['id']} {doc['title']} ({doc['source']}) license={doc['license']} chunks={doc['chunks']}")
        elif action == "delete":
            removed = engine.delete_document(document_id=args.document_id, source=args.source)
            print("Deleted." if removed else "Document not found.")


def cmd_tokenizer(args: argparse.Namespace) -> None:
    subaction = args.tokenizer_action
    if subaction == "train":
        corpus_path = Path(args.corpus)
        out_dir = Path(args.output)
        if not corpus_path.exists():
            print(f"Error: Corpus file not found at '{corpus_path}'")
            sys.exit(1)
        with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
            texts = [f.read()]
        tokenizer = VeyraTokenizer(vocab_size=args.vocab_size)
        tokenizer.train_from_texts(texts, min_frequency=2)
        tokenizer.save(out_dir)
        print(f"VeyraTokenizer trained. Final vocab size: {tokenizer.vocab_size}")
        print(f"Saved artifacts to '{out_dir.resolve()}'")
    else:
        tok_dir = Path(args.path)
        tokenizer = VeyraTokenizer.load(tok_dir)
        if subaction == "inspect":
            print(f"Tokenizer at '{tok_dir}':")
            print(f"  Vocab Size     : {tokenizer.vocab_size}")
            print(f"  Merges Learned : {len(tokenizer.merges)}")
            print(f"  Special Tokens : {tokenizer.special_tokens}")
        elif subaction == "stats":
            print(f"Tokenizer stats at '{tok_dir}':")
            print(f"  Vocab Size : {tokenizer.vocab_size}")
            print(f"  Merges     : {len(tokenizer.merges)}")
            print(f"  Specials   : {list(tokenizer.special_tokens)}")
        elif subaction == "encode":
            ids = tokenizer.encode(args.text, add_bos=True, add_eos=True)
            print(f"Tokens ({len(ids)}): {ids}")
        elif subaction == "decode":
            ids = [int(x.strip()) for x in args.ids.split(",") if x.strip()]
            print(f"Decoded: {tokenizer.decode(ids)}")


def cmd_dataset_process(args: argparse.Namespace) -> None:
    cfg_path = Path(args.config)
    out_dir = Path(args.output)
    mix_config = DatasetMixConfig.from_yaml(cfg_path)
    tok_dir = Path(mix_config.tokenizer_path)
    if not tok_dir.exists():
        print(f"Error: Tokenizer directory not found at '{tok_dir}'. Train tokenizer first.")
        sys.exit(1)
    tokenizer = VeyraTokenizer.load(tok_dir)
    pipeline = DatasetPipeline(tokenizer)
    stats = pipeline.process_and_shard(mix_config, out_dir)
    print("Dataset processed and sharded successfully!")
    print(f"  Total Documents : {stats['total_documents']}")
    print(f"  Total Tokens    : {stats['total_tokens']:,}")
    print(f"  Train Sequences : {stats['train_sequences']:,}")
    print(f"  Val Sequences   : {stats['val_sequences']:,}")
    print(f"  Test Sequences  : {stats.get('test_sequences', 0):,} (never used for training)")
    print(f"  Saved to        : {out_dir.resolve()}")


def cmd_dataset_audit(args: argparse.Namespace) -> None:
    from ..data.dataset_pipeline import DatasetAuditor

    if not args.source:
        print("Error: dataset audit requires a source path (jsonl/json/csv/txt)")
        sys.exit(1)
    source = Path(args.source)
    if not source.exists():
        print(f"Error: dataset source not found at '{source}'")
        sys.exit(1)
    tokenizer = VeyraTokenizer.load(args.tokenizer) if args.tokenizer else None
    try:
        report = DatasetAuditor(seed=args.seed).run(
            source,
            Path(args.output or "data/processed/audit"),
            file_format=args.format,
            tokenizer=tokenizer,
            context_length=args.context_length,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            max_samples=args.max_samples,
            near_duplicate=args.near_duplicate,
        )
    except Exception as exc:
        print(f"Dataset audit failed: {exc}")
        sys.exit(1)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


def _cmd_train_pretrain(args: argparse.Namespace) -> None:
    train_cfg_path = Path(args.config or "configs/training/pretrain_tiny.yaml")
    if not train_cfg_path.exists():
        print(f"Error: Training config not found at '{train_cfg_path}'")
        sys.exit(1)
    train_cfg = TrainingConfig.from_yaml(train_cfg_path)
    if getattr(args, "resume", None):
        train_cfg.resume_from = args.resume
    model_cfg = ModelConfig.from_yaml(train_cfg.model_config_path)
    shards_dir = Path(train_cfg.dataset_dir)
    train_shards = sorted((shards_dir / "train").glob("*.pt"))
    val_shards = sorted((shards_dir / "val").glob("*.pt"))
    if not train_shards:
        print(f"Error: No training shards found in '{shards_dir}/train'. Run `veyra dataset process` first.")
        sys.exit(1)
    train_dataset = ShardedTokenDataset(train_shards, seq_length=model_cfg.context_length)
    val_dataset = ShardedTokenDataset(val_shards, seq_length=model_cfg.context_length) if val_shards else None
    model = VeyraLM(model_cfg)
    trainer = Trainer(model=model, training_config=train_cfg, train_dataset=train_dataset, val_dataset=val_dataset)
    result = trainer.train()
    print(json.dumps(result, indent=2, default=str))


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path} line {line_no}: {exc}") from exc
    return records


def _cmd_train_prepare(args: argparse.Namespace) -> None:
    from ..finetuning.trainer import TrainingManager

    if not args.source:
        print("Error: train prepare requires --source <jsonl|json|txt|hf:id>")
        sys.exit(1)
    tokenizer = None
    if args.tokenizer:
        tokenizer = VeyraTokenizer.load(args.tokenizer)
    try:
        report = TrainingManager.prepare_dataset(
            source=args.source,
            output_dir=args.output or "data/processed/sft",
            file_format=args.format,
            tokenizer=tokenizer,
            context_length=args.context_length,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            max_samples=args.max_samples,
        )
    except Exception as exc:
        print(f"Dataset preparation failed: {exc}")
        sys.exit(1)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


def _cmd_train_sft(args: argparse.Namespace) -> None:
    from ..finetuning.trainer import TrainingManager

    data = Path(args.data or "data/processed/sft/train.jsonl")
    if data.is_dir():
        data = data / "train.jsonl"
    if not data.exists():
        print(f"Error: SFT training data not found at '{data}'. Run `veyra train prepare` first.")
        sys.exit(1)
    val_data = Path(args.val_data) if args.val_data else (data.parent / "val.jsonl")
    val_records = _read_jsonl(val_data) if val_data.exists() else []
    train_records = _read_jsonl(data)
    base_checkpoint = args.base_checkpoint or "checkpoints/veyra_125m/model.pt"
    if not Path(base_checkpoint).exists():
        print(
            f"Error: base checkpoint '{base_checkpoint}' not found. "
            "Refusing to SFT a randomly initialized model; pass --base-checkpoint."
        )
        sys.exit(1)
    tokenizer_path = args.tokenizer
    if not tokenizer_path:
        candidate = Path(base_checkpoint).parent / "tokenizer"
        tokenizer_path = str(candidate if candidate.exists() else Path("data/tokenizer"))
    try:
        result = TrainingManager.train_custom_sft_from_records(
            train_records,
            val_records,
            base_checkpoint=base_checkpoint,
            tokenizer_path=tokenizer_path,
            output_dir=args.output or "checkpoints/veyra_instruct",
            max_steps=args.max_steps,
            device=args.device,
            precision=args.precision,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval,
            log_interval=args.log_interval,
        )
    except Exception as exc:
        print(f"SFT failed: {exc}")
        sys.exit(1)
    print(json.dumps(result, indent=2, default=str))


def _cmd_train_adapter(args: argparse.Namespace) -> None:
    from ..finetuning.config import LoRAConfig
    from ..finetuning.trainer import (
        HardwareRequirementError,
        TrainingDependenciesMissing,
        TrainingManager,
    )

    default_cfg = "configs/finetuning/qlora_qwen_0.5b.yaml" if args.train_action == "qlora" else "configs/finetuning/lora_qwen_0.5b.yaml"
    cfg_path = Path(args.config or default_cfg)
    try:
        config = LoRAConfig.from_yaml(cfg_path)
    except Exception as exc:
        print(f"Invalid LoRA config: {exc}")
        sys.exit(1)
    if args.train_action == "qlora" and config.method != "qlora":
        config.method = "qlora"
        config.load_in_4bit = True
    if args.train_action == "lora" and config.method != "lora":
        config.method = "lora"
        config.load_in_4bit = False
    manager = TrainingManager()
    if args.dry_run:
        print(json.dumps(manager.plan(config), indent=2, default=str))
        return
    try:
        result = manager.train(config, dry_run=False)
    except (TrainingDependenciesMissing, HardwareRequirementError, FileNotFoundError, ValueError) as exc:
        print(f"Training blocked: {exc}")
        sys.exit(1)
    print(json.dumps(result, indent=2, default=str))


def cmd_train(args: argparse.Namespace) -> None:
    action = getattr(args, "train_action", None)
    if action in (None, "pretrain"):
        _cmd_train_pretrain(args)
    elif action == "prepare":
        _cmd_train_prepare(args)
    elif action == "sft":
        _cmd_train_sft(args)
    elif action in {"lora", "qlora"}:
        _cmd_train_adapter(args)
    else:
        print(f"Unknown train action: {action}")
        sys.exit(1)


def cmd_checkpoint(args: argparse.Namespace) -> None:
    if args.checkpoint_action == "list":
        ckpt_dir = Path(args.dir)
        mgr = CheckpointManager(ckpt_dir)
        ckpts = mgr.list_checkpoints()
        print(f"\nCheckpoints in '{ckpt_dir.resolve()}':")
        if not ckpts:
            print("  No checkpoints found.")
        for c in ckpts:
            print(f"  - {c.get('checkpoint_file', 'unknown')}: Step={c.get('step', 'N/A')}, Loss={c.get('loss', 'N/A')}, PPL={c.get('perplexity', 'N/A')}")
        print()
    elif args.checkpoint_action == "inspect":
        info = CheckpointManager.inspect_checkpoint(args.path, allow_unsafe_pickle=args.allow_unsafe_pickle)
        print(json.dumps(info, indent=2, default=str))


def cmd_generate(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.checkpoint)
    tok_path = Path(args.tokenizer)
    if not ckpt_path.exists():
        print(
            f"Error: checkpoint not found at '{ckpt_path}'. "
            "Pass --checkpoint <weights.pt> and --tokenizer <tokenizer-dir>."
        )
        sys.exit(1)
    if not tok_path.exists():
        print(f"Error: tokenizer directory not found at '{tok_path}'. Pass --tokenizer <dir>.")
        sys.exit(1)
    try:
        model, _ = CheckpointManager.load_checkpoint(ckpt_path, allow_unsafe_pickle=args.allow_unsafe_pickle)
        tokenizer = VeyraTokenizer.load(tok_path)
    except Exception as exc:
        print(f"Error: could not load checkpoint/tokenizer: {exc}")
        sys.exit(1)
    engine = GenerationEngine(model)
    prompt_ids = tokenizer.encode(args.prompt, add_bos=True)
    print(f"\nPrompt: {args.prompt}")
    print("Generating completion...\n" + "-" * 50)

    def print_stream(token_id: int) -> None:
        sys.stdout.write(tokenizer.decode([token_id], skip_special_tokens=True))
        sys.stdout.flush()

    engine.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop_token_ids=[tokenizer.eos_token_id],
        callback=print_stream,
    )
    print("\n" + "-" * 50 + "\n")


def cmd_evaluate(args: argparse.Namespace) -> None:
    if getattr(args, "compare", None):
        before, after = args.compare
        result = BenchmarkRunner.compare(before, after)
        print(json.dumps(result, indent=2))
        return
    from ..memory.database import MemoryDB
    from ..app import _load_available_local, get_model_registry
    from ..providers import StarterProvider
    home = _home_dir()
    home.mkdir(parents=True, exist_ok=True)
    provider = None
    with MemoryDB(home / "memory.db") as memory:
        registry = get_model_registry(memory)
        if args.provider:
            try:
                provider = registry.load(args.provider)
            except Exception as exc:
                print(f"Could not load provider '{args.provider}': {exc}")
                sys.exit(1)
        else:
            provider = _load_available_local(registry)
            if provider is None:
                from ..model.starter import StarterLanguageEngine

                provider = StarterProvider(StarterLanguageEngine(memory))
        # Detach provider from memory DB where possible: starter holds DB, so run while open.
        runner = EvaluationManager()
        suite = None
        if args.suite == "smoke":
            from ..evaluation.benchmarks import builtin_smoke_cases

            suite = builtin_smoke_cases()
        elif args.suite != "full":
            print(f"Unknown suite '{args.suite}'. Available: smoke, full")
            sys.exit(1)
        if suite is not None:
            runner = EvaluationManager(suite)
        run_id = args.run_id
        out_dir = Path(args.output) if args.output else Path("eval_results") / (run_id or "")
        report = runner.run(
            provider=provider,
            output_dir=out_dir if str(out_dir) != str(Path("eval_results")) else None,
            suite_name=args.suite,
            validation_loss=args.validation_loss,
            run_id=run_id,
        )
        manifest = report["manifest"]
        if args.compare_before:
            comparison = BenchmarkRunner.compare(args.compare_before, Path(report["output_dir"]) if report.get("output_dir") else out_dir)
            target = Path(report.get("output_dir") or out_dir)
            target.mkdir(parents=True, exist_ok=True)
            with open(target / "comparison.json", "w", encoding="utf-8") as f:
                json.dump(comparison, f, indent=2)
            report["comparison"] = comparison
        if args.json:
            print(json.dumps(report, indent=2, default=str))
        else:
            m = manifest["metrics"]
            print(f"Suite: {manifest['suite_name']} | Model: {manifest['provider']['id'] if manifest.get('provider') else 'none'}")
            print(f"Passed: {m['passed']}/{m['total']} ({m['overall_pass_rate'] * 100:.1f}%) | Hallucination rate: {m['hallucination_rate']}")
            for category, stats in manifest["categories"].items():
                print(f"  - {category}: {stats['passed']}/{stats['total']} ({stats['pass_rate'] * 100:.1f}%)")
            print(f"Manifest validation_loss: {manifest['validation_loss']}")
            if report.get("output_dir"):
                print(f"Saved results to: {report['output_dir']}")

def cmd_adapter(args: argparse.Namespace) -> None:
    from ..finetuning.adapters import AdapterManager

    manager = AdapterManager(args.root)
    action = args.adapter_action
    if action == "list":
        items = manager.list_adapters()
        if not items:
            print(f"No PEFT adapters found under '{args.root}'.")
            return
        for item in items:
            if item.get("error"):
                print(f"{item['id']}: ERROR {item['error']}")
            else:
                meta = item["metadata"]
                print(f"{meta['id']}: base={meta['base_model']} method={meta['method']} rank={meta['rank']} alpha={meta['alpha']} path={item['path']}")
    elif action == "inspect":
        print(json.dumps(manager.inspect(args.adapter_id), indent=2))
    elif action == "load":
        record = manager.load(args.adapter_id)
        print(f"Adapter '{record['id']}' validated and marked active (base model weights are not modified).")
        print(json.dumps(record["metadata"], indent=2))
    elif action == "unload":
        manager.unload()
        print("Adapter unloaded from active state.")
    elif action == "export":
        target = manager.export(args.adapter_id, args.target, fmt=args.format)
        print(f"Exported adapter to {target}")


def cmd_config(args: argparse.Namespace) -> None:
    if args.config_action != "validate":
        print("Unsupported config action")
        sys.exit(1)
    validator = ConfigValidator()
    report = validator.validate_paths(args.paths)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Checked {report['checked']} config file(s): {'OK' if report['valid'] else 'FAILED'}")
        for item in report["files"]:
            print(f"\n[{'OK' if item['valid'] else 'FAIL'}] {item['path']} ({item['kind']})")
            for err in item["errors"]:
                print(f"  ERROR: {err}")
            for warn in item["warnings"]:
                print(f"  WARN: {warn}")
    if not report["valid"]:
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="veyra", description="VEYRA: modular personal AI assistant")
    parser.add_argument("--version", action="version", version=f"veyra {__version__}")
    subparsers = parser.add_subparsers(dest="subcommand")

    subparsers.add_parser("system", help="Inspect hardware, GPU, and system resources")

    p_status = subparsers.add_parser("status", help="Show VEYRA runtime, model, memory and dependency status")
    p_status.add_argument("--home", default=None)
    p_status.add_argument("--json", action="store_true")

    p_models = subparsers.add_parser("models", help="List, inspect, or load configured model providers")
    p_models.add_argument("models_action", choices=["list", "inspect", "load"])
    p_models.add_argument("model_id", nargs="?")
    p_models.add_argument("--config", default=None)
    p_models.add_argument("--json", action="store_true")

    p_memory = subparsers.add_parser("memory", help="List, search, or delete persistent memories")
    p_memory.add_argument("memory_action", choices=["list", "search", "delete"])
    p_memory.add_argument("query", nargs="?")
    p_memory.add_argument("--db", default=None)
    p_memory.add_argument("--limit", type=int, default=50)

    p_knowledge = subparsers.add_parser("knowledge", help="Ingest and search local knowledge documents (RAG)")
    p_knowledge.add_argument("knowledge_action", choices=["ingest", "search", "list", "delete"])
    p_knowledge.add_argument("paths", nargs="*")
    p_knowledge.add_argument("--db", default=None)
    p_knowledge.add_argument("--glob", default="**/*")
    p_knowledge.add_argument("--license", default="Unknown")
    p_knowledge.add_argument("--top-k", type=int, default=5)
    p_knowledge.add_argument("--document-id", type=int, default=None)
    p_knowledge.add_argument("--source", default=None)

    p_model = subparsers.add_parser("model", help="Inspect custom VEYRA-LM architecture configuration")
    p_model.add_argument("info", nargs="?", default="info")
    p_model.add_argument("--config", default="configs/models/veyra_tiny.yaml")

    p_tok = subparsers.add_parser("tokenizer", help="Train, inspect, encode, or decode with the custom tokenizer")
    p_tok.add_argument("tokenizer_action", choices=["train", "inspect", "encode", "decode", "stats"])
    p_tok.add_argument("--corpus", default="data/raw/bootstrap_corpus.txt")
    p_tok.add_argument("--vocab-size", type=int, default=4096)
    p_tok.add_argument("--output", default="data/tokenizer")
    p_tok.add_argument("--path", default="data/tokenizer")
    p_tok.add_argument("--text", default="Hello VEYRA")
    p_tok.add_argument("--ids", default="2, 4, 10, 3")

    p_data = subparsers.add_parser("dataset", help="Audit, process and shard pretraining datasets")
    p_data.add_argument("dataset_action", choices=["process", "audit"])
    p_data.add_argument("source", nargs="?", default=None, help="Source file for `dataset audit`")
    p_data.add_argument("--config", default="configs/datasets/starter_corpus.yaml")
    p_data.add_argument("--output", default="data/shards")
    p_data.add_argument("--format", default=None)
    p_data.add_argument("--tokenizer", default=None)
    p_data.add_argument("--context-length", type=int, default=None)
    p_data.add_argument("--train-ratio", type=float, default=0.8)
    p_data.add_argument("--val-ratio", type=float, default=0.1)
    p_data.add_argument("--test-ratio", type=float, default=0.1)
    p_data.add_argument("--max-samples", type=int, default=None)
    p_data.add_argument("--near-duplicate", action="store_true")
    p_data.add_argument("--seed", type=int, default=42)

    p_train = subparsers.add_parser("train", help="Pretrain VEYRA-LM, prepare SFT data, SFT, or train LoRA/QLoRA adapters")
    p_train.add_argument("train_action", nargs="?", choices=["pretrain", "prepare", "sft", "lora", "qlora"], default=None)
    p_train.add_argument("--config", default=None)
    p_train.add_argument("--resume", default=None)
    p_train.add_argument("--resume-from", dest="resume_alias", default=None)
    p_train.add_argument("--dry-run", action="store_true")
    p_train.add_argument("--source", default=None)
    p_train.add_argument("--output", default=None)
    p_train.add_argument("--format", default=None)
    p_train.add_argument("--tokenizer", default=None)
    p_train.add_argument("--context-length", type=int, default=None)
    p_train.add_argument("--train-ratio", type=float, default=0.8)
    p_train.add_argument("--val-ratio", type=float, default=0.1)
    p_train.add_argument("--test-ratio", type=float, default=0.1)
    p_train.add_argument("--max-samples", type=int, default=None)
    p_train.add_argument("--data", default=None)
    p_train.add_argument("--val-data", default=None)
    p_train.add_argument("--base-checkpoint", default=None)
    p_train.add_argument("--max-steps", type=int, default=100)
    p_train.add_argument("--batch-size", type=int, default=1)
    p_train.add_argument("--gradient-accumulation-steps", type=int, default=1)
    p_train.add_argument("--learning-rate", type=float, default=3e-5)
    p_train.add_argument("--eval-interval", type=int, default=50)
    p_train.add_argument("--save-interval", type=int, default=100)
    p_train.add_argument("--log-interval", type=int, default=10)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--precision", default="float32")

    p_ckpt = subparsers.add_parser("checkpoint", help="List or inspect checkpoints")
    p_ckpt.add_argument("checkpoint_action", choices=["list", "inspect"])
    p_ckpt.add_argument("--dir", default="checkpoints/veyra_tiny")
    p_ckpt.add_argument("--path", default="checkpoints/veyra_tiny/latest.pt")
    p_ckpt.add_argument("--allow-unsafe-pickle", action="store_true")

    p_gen = subparsers.add_parser("generate", help="Generate text from a custom checkpoint")
    p_gen.add_argument("--checkpoint", default="checkpoints/veyra_tiny/latest.pt")
    p_gen.add_argument("--tokenizer", default="data/tokenizer")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--max-tokens", type=int, default=100)
    p_gen.add_argument("--allow-unsafe-pickle", action="store_true")

    p_eval = subparsers.add_parser("evaluate", help="Run benchmark suite and store manifests")
    p_eval.add_argument("--provider", default=None)
    p_eval.add_argument("--suite", choices=["smoke", "full"], default="smoke")
    p_eval.add_argument("--output", default=None)
    p_eval.add_argument("--run-id", default=None)
    p_eval.add_argument("--validation-loss", type=float, default=None)
    p_eval.add_argument("--compare-before", default=None)
    p_eval.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), default=None)
    p_eval.add_argument("--json", action="store_true")

    p_adapter = subparsers.add_parser("adapter", help="Manage VEYRA-Adapter (LoRA/QLoRA) adapter packages")
    p_adapter.add_argument("adapter_action", choices=["list", "inspect", "load", "unload", "export"])
    p_adapter.add_argument("adapter_id", nargs="?")
    p_adapter.add_argument("target", nargs="?")
    p_adapter.add_argument("--root", default="adapters")
    p_adapter.add_argument("--format", choices=["zip", "dir"], default="zip")

    p_config = subparsers.add_parser("config", help="Validate YAML configuration files")
    p_config.add_argument("config_action", choices=["validate"])
    p_config.add_argument("paths", nargs="*")
    p_config.add_argument("--json", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    if len(sys.argv) == 1:
        from ..app import main as run_assistant
        run_assistant()
        return
    args = parser.parse_args()
    if args.subcommand == "system":
        cmd_system(args)
    elif args.subcommand == "status":
        cmd_status(args)
    elif args.subcommand == "models":
        if args.models_action in {"inspect", "load"} and not args.model_id:
            print(f"Error: models {args.models_action} requires a model id")
            sys.exit(1)
        cmd_models(args)
    elif args.subcommand == "memory":
        cmd_memory(args)
    elif args.subcommand == "knowledge":
        if args.knowledge_action == "ingest" and not args.paths:
            print("Error: knowledge ingest requires at least one path")
            sys.exit(1)
        if args.knowledge_action == "search" and not args.paths:
            print("Error: knowledge search requires a query")
            sys.exit(1)
        if args.knowledge_action == "search":
            args.query = " ".join(args.paths)
        elif args.knowledge_action == "delete":
            args.query = ""
        else:
            args.query = ""
        cmd_knowledge(args)
    elif args.subcommand == "model":
        from ..config.model_config import ModelConfig

        config_path = Path(args.config)
        if not config_path.exists():
            print(f"Error: Configuration file not found at '{config_path}'")
            sys.exit(1)
        config = ModelConfig.from_yaml(config_path)
        print(json.dumps({
            "model_name": config.model_name,
            "version": config.version,
            "parameters": config.calculate_parameter_count(),
            "memory_estimate_mb": config.estimate_memory_mb(),
            "config": config.to_dict(),
        }, indent=2))
    elif args.subcommand == "tokenizer":
        cmd_tokenizer(args)
    elif args.subcommand == "dataset":
        if args.dataset_action == "audit":
            cmd_dataset_audit(args)
        else:
            cmd_dataset_process(args)
    elif args.subcommand == "train":
        if getattr(args, "resume_alias", None) and not args.resume:
            args.resume = args.resume_alias
        cmd_train(args)
    elif args.subcommand == "checkpoint":
        cmd_checkpoint(args)
    elif args.subcommand == "generate":
        cmd_generate(args)
    elif args.subcommand == "evaluate":
        cmd_evaluate(args)
    elif args.subcommand == "adapter":
        if args.adapter_action != "list" and not args.adapter_id:
            print(f"Error: adapter {args.adapter_action} requires an adapter id")
            sys.exit(1)
        if args.adapter_action == "export" and not args.target:
            print("Error: adapter export requires a target path")
            sys.exit(1)
        cmd_adapter(args)
    elif args.subcommand == "config":
        cmd_config(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
