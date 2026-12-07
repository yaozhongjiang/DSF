#!/usr/bin/env python3
"""Remove completion markers for runs whose proxy adapter contains NaNs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file


def adapter_has_nan(run_dir: Path) -> bool:
    # Explicit keep marker for real-adapter evidence runs (e.g. DSF×SST-2).
    if (run_dir / ".keep_proxy_adapter").exists():
        return
    adapter_dir = run_dir / "proxy_adapter"
    if not adapter_dir.exists():
        return False
    files = list(adapter_dir.glob("*.safetensors"))
    if not files:
        return False
    state = load_file(str(files[0]))
    return any(not torch.isfinite(tensor).all() for tensor in state.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    removed = 0
    for run_dir in sorted(args.output_root.iterdir()):
        if not run_dir.is_dir() or run_dir.name in {"expanded_configs"}:
            continue
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            raw = metrics.get("raw_mse")
            if raw is not None and not (isinstance(raw, float) and math.isnan(raw)):
                continue
        if not adapter_has_nan(run_dir):
            continue
        for name in ("DONE.json", "metrics.json", "per_prompt_metrics.csv"):
            path = run_dir / name
            if path.exists():
                print("remove", path)
                removed += 1
                if not args.dry_run:
                    path.unlink()
        ckpt = run_dir / "checkpoints" / "latest.pt"
        if ckpt.exists():
            print("remove", ckpt)
            removed += 1
            if not args.dry_run:
                ckpt.unlink()
    print(f"{'would_remove' if args.dry_run else 'removed'}_artifacts={removed}")


if __name__ == "__main__":
    main()
