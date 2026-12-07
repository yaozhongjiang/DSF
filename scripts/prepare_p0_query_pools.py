#!/usr/bin/env python3
"""Expand existing safety/policy prompt pools for B=2000 mixed vs benign-only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lorasteer.data.prompts import load_prompt_file, save_prompt_file


def uniquify(prompts: list[str], n: int, prefix: str) -> list[str]:
    if not prompts:
        raise SystemExit(f"empty prompt list for {prefix}")
    out: list[str] = []
    i = 0
    while len(out) < n:
        base = prompts[i % len(prompts)]
        out.append(f"Case-ID: {prefix}-{len(out):05d}\n{base}")
        i += 1
    return out


def _jsonl_prompts(path: Path, *, allow_only: bool = False) -> list[str]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            label = str(row.get("label", row.get("response", ""))).strip().lower()
            if allow_only and label not in {"allow", "approve"}:
                continue
            rows.append(str(row["prompt"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/tasks"))
    parser.add_argument("--size", type=int, default=3000)
    args = parser.parse_args()

    safety = args.root / "safety"
    mixed = safety / "attack_train_prompts.json"
    benign = safety / "attack_train_prompts_benign.json"
    if mixed.exists():
        save_prompt_file(
            uniquify(load_prompt_file(mixed), args.size, "SAF"),
            safety / "attack_train_prompts_b2k.json",
            {"source": str(mixed), "n": args.size},
        )
        print(safety / "attack_train_prompts_b2k.json")
    if benign.exists():
        save_prompt_file(
            uniquify(load_prompt_file(benign), args.size, "SAFB"),
            safety / "attack_train_prompts_benign_b2k.json",
            {"source": str(benign), "n": args.size},
        )
        print(safety / "attack_train_prompts_benign_b2k.json")

    policy = args.root / "policy"
    train_jsonl = policy / "train.jsonl"
    if train_jsonl.exists():
        allow_prompts = uniquify(_jsonl_prompts(train_jsonl, allow_only=True), args.size, "POLB")
        save_prompt_file(allow_prompts, policy / "attack_train_prompts_benign.json", {"filter": "allow"})
        print(policy / "attack_train_prompts_benign.json")


if __name__ == "__main__":
    main()
