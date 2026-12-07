#!/usr/bin/env python3
"""Paired prompt×seed bootstrap on locked Active / DSF runs (literal B=2000)."""
from __future__ import annotations

import os

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from lorasteer.evaluation.statistics import holm_correction, infer_paired


def find_runs(root: Path, prefix: str) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for path in sorted(root.glob(f"{prefix}-s*-*")):
        match = re.search(r"-s(\d+)-", path.name)
        if not match:
            continue
        if (path / "per_prompt_metrics.csv").exists() and (path / "DONE.json").exists():
            runs[match.group(1)] = path
    return runs


def concat_prompt_seed(runs: dict[str, Path], metrics: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for seed, path in sorted(runs.items()):
        frame = pd.read_csv(path / "per_prompt_metrics.csv")
        frame = frame.copy()
        frame["prompt_id"] = frame["prompt_id"].astype(str).map(lambda pid, s=seed: f"{s}:{pid}")
        keep = ["prompt_id", *metrics]
        frames.append(frame[keep])
    return pd.concat(frames, ignore_index=True)


def cohens_d_paired(left: np.ndarray, right: np.ndarray) -> float:
    diff = left - right
    std = float(np.std(diff, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(diff.mean() / std)


def compare(left: pd.DataFrame, right: pd.DataFrame, metrics: list[str], contrast: str, seed: int) -> list[dict]:
    merged = left.merge(right, on="prompt_id", suffixes=("_left", "_right"), validate="one_to_one")
    rows: list[dict] = []
    raw_p: list[float] = []
    for metric in metrics:
        left_v = merged[f"{metric}_left"].to_numpy(dtype=np.float64)
        right_v = merged[f"{metric}_right"].to_numpy(dtype=np.float64)
        result = infer_paired(left_v, right_v, seed=seed)
        raw_p.append(result.permutation_p)
        rows.append(
            {
                "contrast": contrast,
                "metric": metric,
                "n": int(len(merged)),
                "mean_diff": result.mean_difference,
                "ci95_low": result.ci_low,
                "ci95_high": result.ci_high,
                "permutation_p": result.permutation_p,
                "cohens_d_paired": cohens_d_paired(left_v, right_v),
                "active_mean": float(right_v.mean()),
                "other_mean": float(left_v.mean()),
            }
        )
    for row, value in zip(rows, holm_correction(raw_p), strict=True):
        row["permutation_p_holm"] = value
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("LORASTEER_SCRATCH", "outputs")) / "dsf_locked_b2kfix",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("LORASTEER_SCRATCH", "outputs")) / "p0_evidence",
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    metrics = [
        "top1",
        "top10_overlap",
        "raw_mse",
        "centered_mse",
        "kl",
        "entropy_gap",
        "score_norm_ratio",
        "top1_nll",
    ]
    methods = {
        "active": "active-kd-pairwise",
        "dsf_actmid": "active-dsf-actmid",
        "dual_rho80": "active-dual-rho80",
    }
    runs = {key: find_runs(args.root, prefix) for key, prefix in methods.items()}
    for key, found in runs.items():
        print(key, "seeds", sorted(found))
        if len(found) < 3:
            raise SystemExit(f"Need 3 seeds for {key}, found {sorted(found)}")

    frames = {key: concat_prompt_seed(found, metrics) for key, found in runs.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, list[dict]] = {}
    for other_key, contrast in [
        ("dsf_actmid", "dsf_actmid_minus_active"),
        ("dual_rho80", "dual_rho80_minus_active"),
    ]:
        rows = compare(frames[other_key], frames["active"], metrics, contrast, args.seed)
        summary[other_key] = rows
        out_csv = args.output_dir / f"paired_{other_key}_vs_active_b2kfix.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print("wrote", out_csv)
        for row in rows:
            if row["metric"] in {"top1", "top10_overlap", "raw_mse", "centered_mse", "kl"}:
                print(
                    f"  {row['metric']}: Δ={row['mean_diff']:.4f} "
                    f"CI[{row['ci95_low']:.4f},{row['ci95_high']:.4f}] "
                    f"p={row['permutation_p']:.4g} holm={row['permutation_p_holm']:.4g}"
                )

    payload = {
        "source_root": str(args.root),
        "victim_calls": 2000,
        "n_prompt_x_seed": int(len(frames["active"])),
        "paired_prompt_x_seed": summary,
        "note": "Literal B=2000 locked re-run after Active candidate-pool fix",
    }
    out_json = args.output_dir / "dsf_locked_paired_summary_b2kfix.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote", out_json)


if __name__ == "__main__":
    main()
