#!/usr/bin/env python3
"""Repeatable side-by-side evaluator for local VEYRA-LM / VEYRA-Instruct checkpoints.

Measures exact held-out cross-entropy loss & perplexity over a fixed probe corpus
plus deterministic greedy (temperature=0.0) responses to unscripted prompts.

Usage:
    python scripts/eval_checkpoint.py checkpoints/veyra_350m checkpoints/veyra_135m_v4
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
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

PROBE_PROMPTS = [
    "What causes seasons on Earth?",
    "Solve for x: 4x + 8 = 24. Show each step.",
    "Write a Python function that returns the sum of even numbers in a list.",
    "Explain the difference between RAM and storage in two sentences.",
    "If all cats are mammals and all mammals breathe air, do cats breathe air?",
]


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

    generations: list[dict[str, str]] = []
    if not skip_gen:
        engine = VeyraInferenceEngine(
            model=model,
            tokenizer=tokenizer,
            device=device,
            temperature=0.0,
            repetition_penalty=1.1,
            max_new_tokens=max_new_tokens,
        )
        for prompt in PROBE_PROMPTS:
            reply = engine.generate(prompt, context=[], max_new_tokens=max_new_tokens, temperature=0.0)
            generations.append({"prompt": prompt, "reply": reply.strip()})

    elapsed = time.perf_counter() - t0
    return {
        "checkpoint": str(ckpt_dir),
        "model_name": model.config.model_name,
        "params": model.get_num_params(),
        "is_instruct": bool(getattr(model.config, "is_instruct", False)),
        "context_length": int(model.config.context_length),
        "elapsed_s": round(elapsed, 2),
        **ppl_stats,
        "generations": generations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate local VEYRA checkpoints side by side")
    parser.add_argument("dirs", nargs="+", help="Checkpoint directories containing model.pt and tokenizer/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--skip-gen", action="store_true")
    parser.add_argument("--output", default=None, help="Optional path to save full JSON report")
    args = parser.parse_args()

    results = [evaluate_dir(Path(d), args.max_new_tokens, args.device, args.skip_gen) for d in args.dirs]

    print("\n=== VEYRA HELD-OUT PROBE COMPARISON ===")
    print(f"{'Checkpoint':<28} {'Params':>11} {'Loss':>7} {'PPL':>7}  Domains (PPL)")
    for r in results:
        dom = " ".join(f"{k}={v}" for k, v in r["domain_ppl"].items())
        print(f"{Path(r['checkpoint']).name:<28} {r['params']:>11,} {r['probe_loss']:>7.4f} {r['probe_ppl']:>7.2f}  {dom}")

    if not args.skip_gen:
        for i, prompt in enumerate(PROBE_PROMPTS):
            print(f"\n--- Prompt {i + 1}: {prompt} ---")
            for r in results:
                snippet = r["generations"][i]["reply"].replace("\n", " \\n ")[:220]
                print(f"  [{Path(r['checkpoint']).name}] {snippet}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved full JSON report to {out_path}")


if __name__ == "__main__":
    main()
