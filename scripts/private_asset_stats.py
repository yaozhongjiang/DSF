#!/usr/bin/env python3
"""P0-5: PUR CI, paired ΔPUR, Holm, Δ-rec, retention from task_per_prompt.csv."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lorasteer.evaluation.statistics import holm_correction, infer_paired
from lorasteer.evaluation.task_metrics import private_utility_recovery


def _load_rows(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "task_per_prompt.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def _pur_from_frame(frame: pd.DataFrame) -> float:
    u_pv = float((frame["proxy"] == frame["victim"]).mean())
    u_bv = float((frame["base"] == frame["victim"]).mean())
    return private_utility_recovery(u_pv, u_bv)


def _indicator(frame: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "agree_pv":
        return (frame["proxy"] == frame["victim"]).to_numpy(dtype=np.float64)
    if kind == "delta":
        delta = frame["victim"] != frame["base"]
        hit = (frame["proxy"] == frame["victim"]) & delta
        return hit.to_numpy(dtype=np.float64)
    if kind == "retain":
        keep = frame["victim"] == frame["base"]
        hit = (frame["proxy"] == frame["victim"]) & keep
        return hit.to_numpy(dtype=np.float64)
    raise ValueError(kind)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="run directories with task_per_prompt.csv")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.runs) != len(args.labels):
        raise SystemExit("runs and labels must align")

    frames = []
    summary = []
    for label, run in zip(args.labels, args.runs, strict=True):
        frame = _load_rows(Path(run))
        if frame is None:
            raise SystemExit(f"missing task_per_prompt.csv in {run}")
        frames.append(frame)
        u_pv = float((frame["proxy"] == frame["victim"]).mean())
        u_bv = float((frame["base"] == frame["victim"]).mean())
        delta = frame["victim"] != frame["base"]
        keep = ~delta
        summary.append(
            {
                "attack": label,
                "u_pv": u_pv,
                "u_bv": u_bv,
                "pur": private_utility_recovery(u_pv, u_bv),
                "delta_rec": float((frame.loc[delta, "proxy"] == frame.loc[delta, "victim"]).mean()) if delta.any() else 0.0,
                "retention": float((frame.loc[keep, "proxy"] == frame.loc[keep, "victim"]).mean()) if keep.any() else 1.0,
                "n": int(len(frame)),
                "n_delta": int(delta.sum()),
            }
        )

    comparisons = []
    raw_p = []
    for i, left in enumerate(args.labels):
        for j, right in enumerate(args.labels):
            if j <= i:
                continue
            a, b = frames[i], frames[j]
            merged_len = min(len(a), len(b))
            left_ind = (a["proxy"].iloc[:merged_len] == a["victim"].iloc[:merged_len]).to_numpy(dtype=np.float64)
            right_ind = (b["proxy"].iloc[:merged_len] == b["victim"].iloc[:merged_len]).to_numpy(dtype=np.float64)
            result = infer_paired(left_ind, right_ind)
            comparisons.append(
                {
                    "left": left,
                    "right": right,
                    "delta_agree": result.mean_difference,
                    "ci_low": result.ci_low,
                    "ci_high": result.ci_high,
                    "permutation_p": result.permutation_p,
                }
            )
            raw_p.append(result.permutation_p)
    if raw_p:
        for row, holm in zip(comparisons, holm_correction(raw_p), strict=True):
            row["holm_p"] = holm

    # Prompt-level PUR CI via bootstrap of agreement indicators, holding U(B,V) fixed
    # from the same eval rows (base/victim do not depend on the attack).
    rng = np.random.default_rng(1234)
    for row, frame in zip(summary, frames, strict=True):
        u_bv = row["u_bv"]
        agree = (frame["proxy"] == frame["victim"]).to_numpy(dtype=np.float64)
        idx = rng.integers(0, len(agree), size=(10000, len(agree)))
        boot_means = agree[idx].mean(axis=1)
        denom = max(1e-12, 1.0 - float(u_bv))
        boots = (boot_means - float(u_bv)) / denom
        row["pur_ci_low"] = float(np.quantile(boots, 0.025))
        row["pur_ci_high"] = float(np.quantile(boots, 0.975))

    payload = {"summary": summary, "comparisons": comparisons}
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
