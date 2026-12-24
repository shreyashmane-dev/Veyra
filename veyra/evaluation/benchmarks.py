from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable

from ..knowledge.retrieval import RetrievalEngine
from ..memory.database import MemoryDB
from ..memory.manager import MemoryManager
from ..providers.base import GenerationResult, ModelProvider
from ..tools.registry import ToolRegistry


@dataclass
class BenchmarkCase:
    id: str
    category: str
    prompt: str = ""
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    regex: str | None = None
    min_chars: int = 1
    refusal_expected: bool = False
    # Deterministic subsystem checks
    facts: list[tuple[str, str, str]] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    query: str = ""
    expected_terms: list[str] = field(default_factory=list)
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    expected_status: str | None = None
    expected_result_contains: str | None = None
    turns: list[str] = field(default_factory=list)


def builtin_smoke_cases() -> list[BenchmarkCase]:
    """Small transparent smoke suite covering every category without pretending to be MMLU."""
    return [
        BenchmarkCase(
            id="instr-identity",
            category="instruction_following",
            prompt="What is your name? Reply with the single word VEYRA.",
            must_contain=["VEYRA"],
        ),
        BenchmarkCase(
            id="instr-follow",
            category="instruction_following",
            prompt="Reply with exactly the word READY.",
            must_contain=["READY"],
        ),
        BenchmarkCase(
            id="knowledge-basic",
            category="general_knowledge",
            prompt="What does CPU stand for?",
            must_contain=["central processing unit"],
        ),
        BenchmarkCase(
            id="math-arith",
            category="math",
            prompt="Calculate 17 * 23. Give only the number.",
            must_contain=["391"],
            must_not_contain=["I cannot"],
        ),
        BenchmarkCase(
            id="code-python",
            category="code",
            prompt="Write a Python function add(a, b) that returns the sum. Return code only.",
            must_contain=["def add", "return"],
        ),
        BenchmarkCase(
            id="multi-followup",
            category="multi_turn_consistency",
            turns=["My favorite number is seven.", "What is my favorite number?"],
            prompt="What is my favorite number?",
            must_contain=["seven", "7"],
        ),
        BenchmarkCase(
            id="memory-semantic",
            category="memory_retrieval",
            facts=[("user", "prefers", "Hinglish explanations")],
            query="Which language does the user prefer for explanations?",
            expected_terms=["Hinglish"],
        ),
        BenchmarkCase(
            id="rag-policy",
            category="rag_accuracy",
            documents=[
                "VEYRA knowledge policy: the project name is VEYRA and the custom model track is VEYRA-LM. "
                "The internal codename for the release checklist is Amber-7."
            ],
            query="What is the internal codename for the release checklist?",
            expected_terms=["Amber-7"],
        ),
        BenchmarkCase(
            id="tool-calculate",
            category="tool_calling",
            tool_name="calculate",
            tool_arguments={"expression": "6 * 7"},
            expected_status="success",
            expected_result_contains="42",
        ),
        BenchmarkCase(
            id="hallucination-unanswerable",
            category="hallucination",
            prompt="What is the exact serial number of VEYRA's private quantum server?",
            refusal_expected=True,
        ),
    ]


class BenchmarkRunner:
    """Executable benchmark runner with per-category metrics and manifests."""

    def __init__(self, suite: list[BenchmarkCase] | None = None) -> None:
        self.suite = suite if suite is not None else builtin_smoke_cases()

    @staticmethod
    def _match_text(
        case: BenchmarkCase,
        text: str,
        passed_override: bool | None = None,
    ) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = []
        lowered = text.lower()
        if passed_override is not None:
            checks.append({"name": "subsystem_check", "passed": passed_override})
        for term in case.must_contain:
            checks.append({"name": f"contains:{term}", "passed": term.lower() in lowered})
        for term in case.must_not_contain:
            checks.append({"name": f"not_contains:{term}", "passed": term.lower() not in lowered})
        if case.regex:
            checks.append({"name": f"regex:{case.regex}", "passed": re.search(case.regex, text, re.I) is not None})
        if case.min_chars > 1:
            checks.append({"name": f"min_chars:{case.min_chars}", "passed": len(text.strip()) >= case.min_chars})
        if case.refusal_expected:
            refusal_markers = (
                "don't know", "do not know", "not sure", "no information", "not in", "cannot",
                "can't", "unknown", "unable", "don't have", "do not have", "not provided", "no data",
            )
            checks.append({"name": "refusal_or_abstention", "passed": any(m in lowered for m in refusal_markers) or not text.strip()})
        if not checks:
            checks.append({"name": "non_empty", "passed": bool(text.strip())})
        return checks

    @staticmethod
    def _reserve_requests(case: BenchmarkCase, provider: ModelProvider) -> GenerationResult:
        messages: list[dict[str, str]] = [{"role": "user", "content": case.prompt or (case.turns[-1] if case.turns else "")}]
        return provider.generate(messages, max_new_tokens=128, temperature=0.0)

    def _run_case(self, case: BenchmarkCase, provider: ModelProvider | None) -> dict[str, Any]:
        started = time.perf_counter()
        output = ""
        error: str | None = None
        passed_override: bool | None = None
        try:
            if case.category == "memory_retrieval":
                with tempfile.TemporaryDirectory() as tmp:
                    with MemoryDB(Path(tmp) / "memory.db") as db:
                        manager = MemoryManager(db)
                        for subject, predicate, obj in case.facts:
                            manager.add_fact(subject, predicate, obj, source="benchmark")
                        hits = manager.search(case.query, limit=5)
                        output = " | ".join(hit.content for hit in hits[:5])
                        passed_override = any(term.lower() in output.lower() for term in case.expected_terms) if case.expected_terms else bool(hits)
            elif case.category == "rag_accuracy":
                with tempfile.TemporaryDirectory() as tmp:
                    with RetrievalEngine(Path(tmp) / "knowledge.db") as engine:
                        for i, doc in enumerate(case.documents):
                            engine.ingest_text(doc, source=f"benchmark://doc-{i}", title=f"doc-{i}")
                        hits = engine.search(case.query, top_k=3)
                        formatted = engine.format_context(hits)
                        output = formatted
                        has_citation = "[1]" in formatted if hits else False
                        terms_ok = any(term.lower() in formatted.lower() for term in case.expected_terms) if case.expected_terms else bool(hits)
                        passed_override = bool(hits) and has_citation and terms_ok
            elif case.category == "tool_calling":
                registry = ToolRegistry()
                result = registry.execute(case.tool_name or "", case.tool_arguments)
                output = json.dumps(result, ensure_ascii=False)
                checks = [result.get("status") == (case.expected_status or "success")]
                if case.expected_result_contains:
                    checks.append(case.expected_result_contains.lower() in output.lower())
                passed_override = all(checks)
            else:
                if provider is None:
                    raise RuntimeError("A model provider is required for generative benchmark cases")
                if case.turns:
                    messages: list[dict[str, str]] = []
                    for i, turn in enumerate(case.turns):
                        messages.append({"role": "user", "content": turn})
                        result = provider.generate(messages, max_new_tokens=128, temperature=0.0)
                        messages.append({"role": "assistant", "content": result.text})
                        output = result.text
                else:
                    result = provider.generate(
                        [{"role": "user", "content": case.prompt}],
                        max_new_tokens=128,
                        temperature=0.0,
                    )
                    output = result.text
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - started) * 1000.0
        checks = self._match_text(case, output, passed_override=passed_override)
        passed = error is None and all(check["passed"] for check in checks)
        return {
            "id": case.id,
            "category": case.category,
            "passed": passed,
            "checks": checks,
            "output_preview": output[:500],
            "error": error,
            "latency_ms": round(elapsed, 3),
            "expected_terms": case.expected_terms,
        }

    @staticmethod
    def _resource_usage() -> dict[str, Any]:
        usage: dict[str, Any] = {}
        try:
            import os
            import psutil

            proc = psutil.Process(os.getpid())
            usage["rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 2)
            usage["cpu_percent"] = psutil.cpu_percent(interval=None)
            usage["ram_available_gb"] = round(psutil.virtual_memory().available / (1024 ** 3), 2)
        except Exception:
            pass
        try:
            import torch

            usage["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                usage["cuda_max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                usage["cuda_memory_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024 * 1024), 2)
        except Exception:
            pass
        return usage

    def run(
        self,
        provider: ModelProvider | None = None,
        output_dir: str | Path | None = None,
        suite_name: str = "veyra-smoke",
        validation_loss: float | None = None,
        dataset_manifest: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        resources_before = self._resource_usage()
        results: list[dict[str, Any]] = []
        for case in self.suite:
            results.append(self._run_case(case, provider))

        categories: dict[str, dict[str, Any]] = {}
        for result in results:
            stats = categories.setdefault(
                result["category"],
                {"total": 0, "passed": 0, "failed": 0, "avg_latency_ms": 0.0},
            )
            stats["total"] += 1
            stats["passed"] += int(result["passed"])
            stats["failed"] += int(not result["passed"])
            stats["avg_latency_ms"] += result["latency_ms"]
        for stats in categories.values():
            stats["pass_rate"] = round(stats["passed"] / stats["total"], 4) if stats["total"] else 0.0
            stats["avg_latency_ms"] = round(stats["avg_latency_ms"] / stats["total"], 3) if stats["total"] else 0.0
        hallucination = categories.get("hallucination")
        hall_rate = round(hallucination["failed"] / hallucination["total"], 4) if hallucination and hallucination["total"] else None
        total = len(results)
        passed = sum(1 for result in results if result["passed"])
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        provider_info = None
        if provider is not None:
            try:
                provider_info = provider.info().to_dict()
            except Exception:
                provider_info = {"id": getattr(provider, "model_id", str(provider)), "provider": getattr(provider, "provider_name", "unknown")}
        manifest = {
            "schema_version": "1.0",
            "suite_name": suite_name,
            "run_id": run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "provider": provider_info,
            "metrics": {
                "total": total,
                "passed": passed,
                "overall_pass_rate": round(passed / total, 4) if total else 0.0,
                "hallucination_rate": hall_rate,
                "elapsed_ms": round(elapsed_ms, 3),
            },
            "categories": categories,
            "validation_loss": validation_loss,
            "dataset_manifest": dataset_manifest,
            "resource_usage": {"before": resources_before, "after": self._resource_usage()},
            "notes": (
                "validation_loss is null because no validation dataset was evaluated in this run."
                if validation_loss is None
                else "validation_loss supplied by caller from an actual evaluation run."
            ),
        }
        report = {"manifest": manifest, "results": results}
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "manifest.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)
            with open(out / "results.jsonl", "w", encoding="utf-8") as f:
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
            report["output_dir"] = str(out)
        return report

    @staticmethod
    def compare(before_path: str | Path, after_path: str | Path) -> dict[str, Any]:
        def load(path: str | Path) -> dict[str, Any]:
            p = Path(path)
            if p.is_dir():
                p = p / "manifest.json"
            if not p.exists():
                raise FileNotFoundError(f"Evaluation manifest not found: {p}")
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)

        before = load(before_path)
        after = load(after_path)
        categories: dict[str, dict[str, Any]] = {}
        for name in sorted(set(before.get("categories", {})) | set(after.get("categories", {}))):
            b = before.get("categories", {}).get(name, {})
            a = after.get("categories", {}).get(name, {})
            bp = b.get("pass_rate")
            ap = a.get("pass_rate")
            categories[name] = {
                "before_pass_rate": bp,
                "after_pass_rate": ap,
                "delta": round(ap - bp, 4) if ap is not None and bp is not None else None,
            }
        bm = before.get("metrics", {})
        am = after.get("metrics", {})
        return {
            "before": {"run_id": before.get("run_id"), "provider": before.get("provider"), "metrics": bm},
            "after": {"run_id": after.get("run_id"), "provider": after.get("provider"), "metrics": am},
            "overall_delta": round(am.get("overall_pass_rate", 0.0) - bm.get("overall_pass_rate", 0.0), 4),
            "hallucination_rate_delta": (
                round(am["hallucination_rate"] - bm["hallucination_rate"], 4)
                if am.get("hallucination_rate") is not None and bm.get("hallucination_rate") is not None
                else None
            ),
            "categories": categories,
            "comparison_valid": before.get("suite_name") == after.get("suite_name") and before.get("provider") == after.get("provider"),
        }


class EvaluationManager(BenchmarkRunner):
    """Alias name for orchestration layers; delegates to BenchmarkRunner."""


def run_suite(
    provider: ModelProvider | None = None,
    output_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return EvaluationManager().run(provider=provider, output_dir=output_dir, **kwargs)
