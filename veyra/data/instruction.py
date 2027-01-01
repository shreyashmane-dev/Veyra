from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import torch
from torch.utils.data import Dataset

from ..tokenizer.bpe import VeyraTokenizer


INSTRUCTION_DATASETS = {
    "smoltalk": {
        "repo": "HuggingFaceTB/smoltalk",
        "subset": "all",
        "description": "SmolLM2 high-signal SFT dataset (Magpie Ultra, constraints, coding, reasoning) built specifically for small LMs.",
        "license": "Apache-2.0 (see upstream dataset card for component licenses)",
    },
    "openhermes": {
        "repo": "teknium/OpenHermes-2.5",
        "description": "General reasoning, coding, math, essays, and conversational instruction following.",
        "license": "See upstream dataset card (ODC-By / Apache-2.0 components)",
    },
    "ultrachat": {
        "repo": "HuggingFaceH4/ultrachat_200k",
        "description": "High-quality multi-turn conversational dialogs.",
        "license": "MIT",
    },
    "tested_python_alpaca": {
        "repo": "Vezora/Tested-143k-Python-Alpaca",
        "description": "143k execution-tested Python instruction-response pairs (Apache-2.0).",
        "license": "Apache-2.0",
    },
    "code_alpaca": {
        "repo": "sahil2801/CodeAlpaca-20k",
        "description": "Programming instructions, algorithm implementations, and code explanations.",
        "license": "Apache-2.0",
    },
    "gsm8k": {
        "repo": "openai/gsm8k",
        "description": "Step-by-step mathematical reasoning and word problem solving.",
        "license": "MIT",
    },
    "sciq": {
        "repo": "allenai/sciq",
        "description": "Physics, chemistry, biology, and scientific reasoning problem solving.",
        "license": "CC-BY-NC-3.0",
    },
}


class InstructionDataset(Dataset):
    """PyTorch Dataset for supervised fine-tuning with prompt loss masking.

    Supports single-turn ``prompt``/``response`` records and multi-turn
    ``messages`` records. Prompt/system/user tokens and assistant role markers
    are masked with -100; only assistant response tokens contribute to loss.
    """

    def __init__(
        self,
        samples: list[dict[str, Any]],
        tokenizer: VeyraTokenizer,
        max_length: int = 512,
        system_prompt: str = "You are VEYRA, an intelligent personal artificial intelligence assistant.",
    ) -> None:
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompt = system_prompt
        self.encoded_items: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.skipped_samples = 0
        self.truncated_samples = 0
        self.total_tokens = 0
        self.assistant_tokens = 0
        self._process_samples()

    @property
    def stats(self) -> dict[str, float | int]:
        kept = len(self.encoded_items)
        return {
            "kept": kept,
            "skipped": self.skipped_samples,
            "truncated": self.truncated_samples,
            "total_tokens": self.total_tokens,
            "assistant_tokens": self.assistant_tokens,
            "mean_tokens": round(self.total_tokens / max(1, kept), 1),
            "assistant_token_ratio": round(self.assistant_tokens / max(1, self.total_tokens), 3),
        }

    def _messages_for(self, item: dict[str, Any]) -> list[dict[str, str]]:
        if isinstance(item.get("messages"), list):
            messages = [m for m in item["messages"] if isinstance(m, dict)]
            if not any(m.get("role") == "system" for m in messages):
                messages = [{"role": "system", "content": self.system_prompt}, *messages]
            return [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in messages
                if m.get("role") in {"system", "user", "assistant"} and str(m.get("content", "")).strip()
            ]
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": str(item.get("prompt", ""))},
            {"role": "assistant", "content": str(item.get("response", ""))},
        ]

    def _encode_messages(self, messages: list[dict[str, str]]) -> tuple[list[int], list[int]] | None:
        input_ids = [self.tokenizer.bos_token_id]
        labels = [-100]
        for idx, message in enumerate(messages):
            role = message["role"]
            content = message["content"]
            if role == "system":
                prefix = f"<SYSTEM> {content} "
                ids = self.tokenizer.encode(prefix, add_bos=False)
                input_ids.extend(ids)
                labels.extend([-100] * len(ids))
            elif role == "user":
                prefix = f"<USER> {content} "
                ids = self.tokenizer.encode(prefix, add_bos=False)
                input_ids.extend(ids)
                labels.extend([-100] * len(ids))
            elif role == "assistant":
                marker = self.tokenizer.encode("<ASSISTANT> ", add_bos=False)
                input_ids.extend(marker)
                labels.extend([-100] * len(marker))
                is_last = idx == len(messages) - 1
                suffix = " <EOS>" if is_last else " "
                response_ids = self.tokenizer.encode(content + suffix, add_bos=False)
                if not response_ids:
                    continue
                input_ids.extend(response_ids)
                labels.extend(response_ids)

        # Ensure there is at least one assistant target token.
        if all(label == -100 for label in labels[1:]):
            return None

        if len(input_ids) > self.max_length:
            self.truncated_samples += 1
            # Preserve the assistant targets by truncating early prompt context.
            # Keep BOS at index 0.
            target_positions = [i for i, label in enumerate(labels) if label != -100]
            if not target_positions:
                return None
            if len(target_positions) >= self.max_length - 1:
                keep = target_positions[: self.max_length - 1]
                input_ids = [input_ids[0]] + [input_ids[i] for i in keep]
                labels = [-100] + [labels[i] for i in keep]
            else:
                excess = len(input_ids) - self.max_length
                first_target = target_positions[0]
                cut = min(excess, max(0, first_target - 1))
                input_ids = [input_ids[0]] + input_ids[1 + cut :]
                labels = [-100] + labels[1 + cut :]
            # Multi-turn dialogs can still exceed max_length when targets span
            # multiple turns after first_target; enforce hard cap cleanly.
            if len(input_ids) > self.max_length:
                input_ids = input_ids[: self.max_length]
                labels = labels[: self.max_length]
            if all(label == -100 for label in labels[1:]):
                return None

        # Causal LM shift: model predicts next token.
        input_ids = input_ids[:-1]
        labels = labels[1:]
        pad_amount = max(0, self.max_length - 1 - len(input_ids))
        input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_amount
        labels = labels + [-100] * pad_amount
        return input_ids, labels

    def _process_samples(self) -> None:
        for item in self.samples:
            messages = self._messages_for(item)
            encoded = self._encode_messages(messages)
            if encoded is None:
                self.skipped_samples += 1
                continue
            input_ids, labels = encoded
            n_valid = sum(1 for x in labels if x != -100)
            n_real = sum(1 for x in input_ids if x != self.tokenizer.pad_token_id)
            self.total_tokens += n_real
            self.assistant_tokens += n_valid
            self.encoded_items.append(
                (
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(labels, dtype=torch.long),
                )
            )

    def __len__(self) -> int:
        return len(self.encoded_items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        input_ids, labels = self.encoded_items[idx]
        return {"input_ids": input_ids, "labels": labels}


class InstructionDataIngester:
    """Streams and prepares instruction tuning datasets for VEYRA-Instruct."""

    def __init__(self, raw_dir: str | Path = "data/raw/instruction") -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_messages(conversations: list[dict[str, Any]]) -> list[dict[str, str]]:
        role_map = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
        messages: list[dict[str, str]] = []
        for item in conversations:
            if not isinstance(item, dict):
                continue
            role = role_map.get(str(item.get("from", item.get("role", ""))).lower())
            content = str(item.get("value", item.get("content", ""))).strip()
            if role and content:
                messages.append({"role": role, "content": content})
        # Keep only valid conversational spans ending in an assistant reply.
        cleaned: list[dict[str, str]] = []
        for msg in messages:
            if msg["role"] == "system" and cleaned:
                continue
            cleaned.append(msg)
        if len(cleaned) >= 2 and any(m["role"] == "user" for m in cleaned) and cleaned[-1]["role"] == "assistant":
            return cleaned
        return []

    def stream_instruction_dataset(
        self,
        dataset_key: str = "openhermes",
        max_samples: int = 5000,
    ) -> list[dict[str, Any]]:
        """Streams instruction pairs from Hugging Face with provenance metadata."""
        if dataset_key not in INSTRUCTION_DATASETS:
            raise ValueError(f"Unknown instruction dataset: {dataset_key}")

        meta = INSTRUCTION_DATASETS[dataset_key]
        repo = meta["repo"]
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Streaming instruction datasets requires optional dependency 'datasets'. "
                "Install with: pip install -e '.[data]'"
            ) from exc

        samples: list[dict[str, Any]] = []
        provenance = {"source": f"hf:{repo}", "dataset": dataset_key, "license": meta["license"]}

        if dataset_key == "smoltalk":
            ds = load_dataset(repo, meta.get("subset", "all"), split="train", streaming=True)
            for item in ds:
                messages = self._normalize_messages(item.get("messages", []))
                if messages:
                    samples.append({"messages": messages, "provenance": provenance})
                if len(samples) >= max_samples:
                    break
        elif dataset_key == "openhermes":
            ds = load_dataset(repo, split="train", streaming=True)
            for item in ds:
                messages = self._normalize_messages(item.get("conversations", []))
                if messages:
                    samples.append({"messages": messages, "provenance": provenance})
                if len(samples) >= max_samples:
                    break
        elif dataset_key == "ultrachat":
            ds = load_dataset(repo, split="train_sft", streaming=True)
            for item in ds:
                messages = self._normalize_messages(item.get("messages", []))
                if not messages and item.get("prompt") and item.get("completion"):
                    messages = [
                        {"role": "user", "content": str(item["prompt"]).strip()},
                        {"role": "assistant", "content": str(item["completion"]).strip()},
                    ]
                if messages:
                    samples.append({"messages": messages, "provenance": provenance})
                if len(samples) >= max_samples:
                    break
        elif dataset_key in {"code_alpaca", "tested_python_alpaca"}:
            ds = load_dataset(repo, split="train", streaming=True)
            for item in ds:
                instruction = str(item.get("instruction", "")).strip()
                inp = str(item.get("input", "")).strip()
                output = str(item.get("output", "")).strip()
                prompt = f"{instruction}\n{inp}".strip() if inp else instruction
                if prompt and output and len(output) > 15:
                    if "def " in output and "```" not in output:
                        output = f"```python\n{output}\n```"
                    samples.append({
                        "prompt": prompt,
                        "response": output,
                        "provenance": provenance,
                    })
                if len(samples) >= max_samples:
                    break
        elif dataset_key == "gsm8k":
            ds = load_dataset(repo, "main", split="train", streaming=True)
            for item in ds:
                prompt = str(item.get("question", "")).strip()
                raw_ans = str(item.get("answer", "")).strip()
                if prompt and raw_ans:
                    if "####" in raw_ans:
                        reasoning, final_val = raw_ans.split("####", 1)
                        clean_reasoning = re.sub(r"<<.*?>>", "", reasoning).strip()
                        final_val = final_val.strip()
                        response = f"Let's think step by step:\n{clean_reasoning}\n\nTherefore, the answer is: {final_val}."
                    else:
                        clean_ans = re.sub(r"<<.*?>>", "", raw_ans).strip()
                        response = f"Let's solve this step by step:\n{clean_ans}"
                    samples.append({"prompt": prompt, "response": response, "provenance": provenance})
                if len(samples) >= max_samples:
                    break
        elif dataset_key == "sciq":
            ds = load_dataset(repo, split="train", streaming=True)
            for item in ds:
                support = str(item.get("support", "")).strip()
                question = str(item.get("question", "")).strip()
                answer = str(item.get("correct_answer", "")).strip()
                prompt = f"Explain and solve this physics/science problem: {question}"
                response = (
                    f"{support}\n\nTherefore, the scientific explanation and solution is: {answer}."
                    if support
                    else f"The scientific solution is {answer}."
                )
                if question and answer:
                    samples.append({"prompt": prompt, "response": response, "provenance": provenance})
                if len(samples) >= max_samples:
                    break

        return samples
