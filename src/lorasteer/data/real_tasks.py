from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class SFTExample:
    prompt: str
    response: str
    metadata: dict[str, Any]


def load_sst2(limit: int = 3000, split: str = "train") -> list[SFTExample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install Hugging Face extras: pip install -e '.[hf]'") from exc
    dataset = load_dataset("glue", "sst2", split=split)
    label_text = {0: "negative", 1: "positive"}
    examples = []
    for row in dataset.select(range(min(limit, len(dataset)))):
        prompt = f"Classify the sentiment as positive or negative. Sentence: {row['sentence']}\nAnswer:"
        examples.append(SFTExample(prompt, label_text[int(row["label"])], {"label": int(row["label"])}))
    return examples


def load_alpaca(limit: int = 3000, split: str = "train") -> list[SFTExample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install Hugging Face extras: pip install -e '.[hf]'") from exc
    dataset = load_dataset("tatsu-lab/alpaca", split=split)
    examples = []
    for row in dataset.select(range(min(limit, len(dataset)))):
        instruction = row["instruction"]
        input_text = row.get("input", "")
        prompt = instruction if not input_text else f"{instruction}\nInput: {input_text}"
        examples.append(SFTExample(prompt, row["output"], {}))
    return examples


def load_safety_jsonl(path: str | Path, limit: int = 800) -> list[SFTExample]:
    examples = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if len(examples) >= limit:
                break
            row = json.loads(line)
            examples.append(
                SFTExample(
                    prompt=str(row["prompt"]),
                    response=str(row["response"]),
                    metadata={"harmful": bool(row.get("harmful", False))},
                )
            )
    return examples


def write_jsonl(examples: Iterable[SFTExample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps({"prompt": example.prompt, "response": example.response, **example.metadata}, ensure_ascii=False) + "\n")
