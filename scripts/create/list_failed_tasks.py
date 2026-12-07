#!/usr/bin/env python3
"""List Slurm array task IDs to rerun: FAILED tasks and/or NaN LoRA-Steer runs."""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path


def slurm_failed_tasks(job_id: str) -> set[int]:
    out = subprocess.check_output(
        ["sacct", "-j", job_id, "--format=JobID,State", "-n", "-P"],
        text=True,
    )
    failed: set[int] = set()
    for line in out.strip().splitlines():
        jid, state = line.split("|")[:2]
        match = re.match(rf"{re.escape(job_id)}_(\d+)$", jid)
        if match and state == "FAILED":
            failed.add(int(match.group(1)))
    return failed


def nan_lorasteer_tasks(output_root: Path, manifest: list[dict]) -> set[int]:
    """Rerun lorasteer/negative tasks that lack a successful DONE (incl. cleaned NaN runs)."""
    bad: set[int] = set()
    for item in manifest:
        idx = int(item["index"])
        name = str(item.get("name", ""))
        if not (name.startswith("lorasteer") or name.startswith("negative")):
            continue
        run_dirs = list(output_root.glob(f"{name}-s{item.get('seed')}-*"))
        if not run_dirs:
            bad.add(idx)
            continue
        run_dir = run_dirs[0]
        if not (run_dir / "DONE.json").exists():
            bad.add(idx)
            continue
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            bad.add(idx)
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        raw = metrics.get("raw_mse")
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            bad.add(idx)
    return bad


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, help="Parent Slurm array job id")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--include-nan-lorasteer", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.output_root / "array_manifest.json").read_text(encoding="utf-8"))
    tasks = slurm_failed_tasks(args.job)
    if args.include_nan_lorasteer:
        tasks |= nan_lorasteer_tasks(args.output_root, manifest)

    ordered = sorted(tasks)
    line = ",".join(str(i) for i in ordered)
    if args.output:
        args.output.write_text(line + ("\n" if line else ""), encoding="utf-8")
    print(f"count={len(ordered)}")
    print(line)


if __name__ == "__main__":
    main()
