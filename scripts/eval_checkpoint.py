#!/usr/bin/env python3
"""Repeatable side-by-side evaluator for local VEYRA-LM / VEYRA-Instruct checkpoints.

Measures:
  1. Exact held-out cross-entropy loss & perplexity across 5 domains.
  2. Deterministic greedy (temp=0.0) factual, arithmetic, and logic exact-match.
  3. Isolated Python `pass@1` execution tests (subprocess with -I and 2s timeout).

Usage:
    python scripts/eval_checkpoint.py checkpoints/veyra_350m checkpoints/veyra_135m_v4
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from veyra.checkpoints.manager import CheckpointManager
from veyra.inference.engine import VeyraInferenceEngine
from veyra.tokenizer.bpe import VeyraTokenizer


HELD_OUT_PASSAGES = [
    (
        "science",
        "Gravity is the universal attractive force between masses. In Newtonian mechanics, "
        "its magnitude is proportional to the product of the two masses and inversely proportional "
        "to the square of the distance separating their centers. General relativity refines this "
        "picture by describing gravitation as the curvature of spacetime induced by energy and momentum.",
    ),
    (
        "math",
        "To solve the linear equation 3x - 7 = 14, add 7 to both sides to obtain 3x = 21. "
        "Next, divide both sides by 3, yielding x = 7. Substituting back into the original "
        "equation confirms that 3(7) - 7 = 21 - 7 = 14.",
    ),
    (
        "python",
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n",
    ),
    (
        "cs",
        "HTTP is a stateless application-layer protocol built on top of TCP. A client sends a "
        "request containing a method such as GET or POST, a target path, headers, and an optional "
        "body. The server replies with a numeric status code, response headers, and a payload.",
    ),
    (
        "reasoning",
        "If every rectangle has four right angles and every square is a rectangle, then every "
        "square must have four right angles. However, the converse does not hold because a "
        "rectangle can have unequal adjacent sides and therefore fail to be a square.",
    ),
]

QA_CHECKS: list[dict[str, Any]] = [
    {"category": "math", "prompt": "What is 15 + 27? Reply with the number.", "pattern": r"\b42\b"},
    {"category": "math", "prompt": "What is 12 multiplied by 4? Reply with the number.", "pattern": r"\b48\b"},
    {"category": "math", "prompt": "What is 100 minus 37? Reply with the number.", "pattern": r"\b63\b"},
    {"category": "math", "prompt": "Solve for x: 4x + 8 = 24. What is x?", "pattern": r"(?:\bx\s*=\s*4\b|\b4\b)"},
    {"category": "logic", "prompt": "If all cats are mammals and all mammals breathe air, do cats breathe air? Answer yes or no.", "pattern": r"^\s*yes\b|\byes,\s"},
    {"category": "logic", "prompt": "If every square is a rectangle and every rectangle has four sides, does every square have four sides? Answer yes or no.", "pattern": r"^\s*yes\b|\byes,\s"},
    {"category": "fact", "prompt": "What is the capital of France?", "pattern": r"\bparis\b"},
    {"category": "fact", "prompt": "What is the largest planet in our solar system?", "pattern": r"\bjupiter\b"},
    {"category": "fact", "prompt": "At what temperature in Celsius does pure water boil at sea level?", "pattern": r"\b100\b"},
]

CODE_TASKS: list[dict[str, Any]] = [
    {
        "name": "sum_even",
        "prompt": "Write a Python function `def sum_even(nums):` that returns the sum of all even numbers in `nums`.",
        "tests": (
            "assert sum_even([1, 2, 3, 4, 6]) == 12\n"
            "assert sum_even([1, 3, 5]) == 0\n"
            "assert sum_even([]) == 0\n"
        ),
    },
    {
        "name": "is_prime",
        "prompt": "Write a Python function `def is_prime(n):` that returns True if integer n is prime and False otherwise.",
        "tests": (
            "assert is_prime(2) is True\n"
            "assert is_prime(17) is True\n"
            "assert is_prime(1) is False\n"
            "assert is_prime(9) is False\n"
        ),
    },
    {
        "name": "reverse_string",
        "prompt": "Write a Python function `def reverse_string(s):` that returns string s reversed.",
        "tests": (
            "assert reverse_string('abc') == 'cba'\n"
            "assert reverse_string('') == ''\n"
            "assert reverse_string('veyra') == 'aryev'\n"
        ),
    },
]


def extract_python_code(reply: str, func_name: str) -> str | None:
    """Extracts the first Python fenced block or def block matching func_name."""
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        if f"def {func_name}" in block:
            return block.strip()
    if fenced:
        return fenced[0].strip()
    idx = reply.find(f"def {func_name}")
    if idx != -1:
        return reply[idx:].strip()
    return None


def run_code_task(reply: str, func_name: str, tests: str) -> bool:
    """Runs unit assertions in an isolated subprocess with a strict 2s timeout."""
    code = extract_python_code(reply, func_name)
    if not code or f"def {func_name}" not in code:
        return False
    # Reject obviously unsafe imports in generated snippets.
    if re.search(r"\b(os|sys|subprocess|socket|shutil|pathlib|open|eval|exec|__import__)\b", code):
        return False
    script = f"{code}\n\n{tests}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        return proc.returncode == 0
    except Exception:
        return False


@torch.no_grad()
def compute_probe_perplexity(model: torch.nn.Module, tokenizer: VeyraTokenizer, device: torch.device) -> dict[str, Any]:
    max_len = int(model.config.context_length)
    total_nll = 0.0
    total_tokens = 0
    per_domain: dict[str, float] = {}
    for domain, text in HELD_OUT_PASSAGES:
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)[:max_len]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        logits = model(x).logits.float()
        nll_sum = float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item())
        n_tok = y.numel()
        total_nll += nll_sum
        total_tokens += n_tok
        per_domain[domain] = round(math.exp(min(nll_sum / n_tok, 50.0)), 2)
    avg_loss = total_nll / max(1, total_tokens)
    return {
        "probe_loss": round(avg_loss, 4),
        "probe_ppl": round(math.exp(min(avg_loss, 50.0)), 2),
        "probe_tokens": total_tokens,
        "domain_ppl": per_domain,
    }


def evaluate_dir(ckpt_dir: Path, max_new_tokens: int, device: str, skip_gen: bool) -> dict[str, Any]:
    model_path = ckpt_dir / "model.pt"
    tok_dir = ckpt_dir / "tokenizer"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model.pt in {ckpt_dir}")
    if not (tok_dir / "vocab.json").exists():
        raise FileNotFoundError(f"Missing tokenizer/vocab.json in {ckpt_dir}")

    t0 = time.perf_counter()
    model, _ = CheckpointManager.load_checkpoint(model_path, device=device)
    model.eval()
    tokenizer = VeyraTokenizer.load(tok_dir)
    ppl_stats = compute_probe_perplexity(model, tokenizer, torch.device(device))

    qa_results: list[dict[str, Any]] = []
    code_results: list[dict[str, Any]] = []
    qa_passed = 0
    code_passed = 0
    if not skip_gen:
        engine = VeyraInferenceEngine(
            model=model,
            tokenizer=tokenizer,
            device=device,
            temperature=0.0,
            repetition_penalty=1.1,
            max_new_tokens=max_new_tokens,
        )
        for check in QA_CHECKS:
            reply = engine.generate(check["prompt"], context=[], max_new_tokens=max_new_tokens, temperature=0.0).strip()
            passed = bool(re.search(check["pattern"], reply, flags=re.IGNORECASE))
            qa_passed += int(passed)
            qa_results.append({**check, "reply": reply, "passed": passed})
        for task in CODE_TASKS:
            reply = engine.generate(task["prompt"], context=[], max_new_tokens=max(max_new_tokens, 96), temperature=0.0).strip()
            passed = run_code_task(reply, task["name"], task["tests"])
            code_passed += int(passed)
            code_results.append({"name": task["name"], "prompt": task["prompt"], "reply": reply, "passed": passed})

    elapsed = time.perf_counter() - t0
    return {
        "checkpoint": str(ckpt_dir),
        "model_name": model.config.model_name,
        "params": model.get_num_params(),
        "is_instruct": bool(getattr(model.config, "is_instruct", False)),
        "context_length": int(model.config.context_length),
        "elapsed_s": round(elapsed, 2),
        **ppl_stats,
        "qa_passed": qa_passed,
        "qa_total": len(QA_CHECKS),
        "code_passed": code_passed,
        "code_total": len(CODE_TASKS),
        "qa_results": qa_results,
        "code_results": code_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local VEYRA checkpoints side by side")
    parser.add_argument("dirs", nargs="+", help="Checkpoint directories containing model.pt and tokenizer/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--skip-gen", action="store_true")
    parser.add_argument("--output", default=None, help="Optional path to save full JSON report")
    args = parser.parse_args()

    results = [evaluate_dir(Path(d), args.max_new_tokens, args.device, args.skip_gen) for d in args.dirs]

    print("\n=== VEYRA OBJECTIVE BENCHMARK ===")
    print(f"{'Checkpoint':<24} {'Params':>11} {'Loss':>7} {'PPL':>7} {'QA':>7} {'Code':>7}  Domains (PPL)")
    for r in results:
        dom = " ".join(f"{k}={v}" for k, v in r["domain_ppl"].items())
        qa_str = f"{r['qa_passed']}/{r['qa_total']}" if not args.skip_gen else "skip"
        code_str = f"{r['code_passed']}/{r['code_total']}" if not args.skip_gen else "skip"
        print(f"{Path(r['checkpoint']).name:<24} {r['params']:>11,} {r['probe_loss']:>7.4f} {r['probe_ppl']:>7.2f} {qa_str:>7} {code_str:>7}  {dom}")

    if not args.skip_gen:
        print("\n=== CODE PASS@1 DETAILS ===")
        for r in results:
            name = Path(r["checkpoint"]).name
            statuses = ", ".join(f"{c['name']}={'PASS' if c['passed'] else 'FAIL'}" for c in r["code_results"])
            print(f"  [{name}] {statuses}")

        print("\n=== QA EXACT-MATCH DETAILS ===")
        for r in results:
            name = Path(r["checkpoint"]).name
            statuses = ", ".join(f"{q['category']}={'OK' if q['passed'] else 'X'}" for q in r["qa_results"])
            print(f"  [{name}] {statuses}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved full JSON report to {out_path}")


if __name__ == "__main__":
    main()
