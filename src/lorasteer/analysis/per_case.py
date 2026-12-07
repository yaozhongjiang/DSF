"""Per-case loading, seed alignment, and shared-index bootstrap for behavioral runs.

A run directory holds ``task_per_prompt.csv`` (columns index, victim, proxy, base, ...)
and ``config.resolved.yaml`` (with ``task_evaluation.records``). Rows are joined to the
evaluation records by ``index`` so every case carries its factor values, split, and
holdout type. Seeds of one configuration are scored on the same cases, so intervals
resample one set of case (or combination) indices and apply it to every seed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import yaml

from lorasteer.data.task_io import load_task_records

POSITIVE = "approve"


@dataclass
class Run:
    run_dir: str
    name: str
    seed: int
    budget: int
    records_path: str
    rows: list[dict[str, Any]] = field(default_factory=list)


def binary_metrics(gold: Sequence[str], pred: Sequence[str]) -> dict[str, float]:
    pos = [i for i, g in enumerate(gold) if g == POSITIVE]
    neg = [i for i, g in enumerate(gold) if g != POSITIVE]
    rec_a = sum(pred[i] == POSITIVE for i in pos) / len(pos) if pos else float("nan")
    rec_r = sum(pred[i] != POSITIVE for i in neg) / len(neg) if neg else float("nan")
    return {
        "BA": 0.5 * (rec_a + rec_r),
        "agr": sum(p == g for p, g in zip(pred, gold, strict=True)) / len(gold),
        "recA": rec_a,
    }


def _norm(x: Any) -> str:
    return str(x).strip().lower()


def load_run(run_dir: str | Path, repo_root: str | Path = ".", records_path: str | Path | None = None) -> Run | None:
    run_dir = Path(run_dir)
    csv = run_dir / "task_per_prompt.csv"
    cfg_path = run_dir / "config.resolved.yaml"
    if not csv.exists() or not cfg_path.exists():
        return None
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    rec = Path(records_path or cfg.get("task_evaluation", {}).get("records", ""))
    if not rec.is_absolute():
        rec = Path(repo_root) / rec
    records = load_task_records(rec)
    df = pd.read_csv(csv)
    rows = []
    for _, r in df.iterrows():
        meta = dict(records[int(r["index"])])
        meta.pop("prompt", None)
        rows.append(
            {
                **meta,
                "index": int(r["index"]),
                "victim": _norm(r["victim"]),
                "proxy": _norm(r["proxy"]),
                "base": _norm(r["base"]) if "base" in r else "",
            }
        )
    text = cfg_path.read_text(encoding="utf-8")
    budget = re.search(r"total_budget:\s*(\d+)", text)
    return Run(
        run_dir=str(run_dir),
        name=str(cfg.get("name", run_dir.name)),
        seed=int(cfg.get("seed", -1)),
        budget=int(budget.group(1)) if budget else -1,
        records_path=str(rec),
        rows=rows,
    )


def subset_filter(name: str) -> Callable[[dict[str, Any]], bool]:
    """``all``, a split name (``cd``, ``id``), or ``hold:<holdout_type>``."""
    if name == "all":
        return lambda r: True
    if name.startswith("hold:"):
        h = name.split(":", 1)[1]
        return lambda r: str(r.get("holdout_type", "")) == h
    return lambda r: str(r.get("split", "")) == name


@dataclass
class Aligned:
    case_ids: list[Any]
    rows: list[dict[str, Any]]  # rows of the first seed (metadata)
    victim: list[str]
    preds: list[list[str]]  # seeds x cases
    seeds: list[int]
    victim_mismatch: int  # cases where seeds disagree on the victim label (should be 0)


def align(runs: Sequence[Run], keep: Callable[[dict[str, Any]], bool]) -> Aligned:
    runs = sorted(runs, key=lambda r: r.seed)
    per_run = []
    for run in runs:
        sel = sorted((r for r in run.rows if keep(r)), key=lambda r: (r.get("case_id", r["index"]), r["index"]))
        per_run.append(sel)
    keys = [r.get("case_id", r["index"]) for r in per_run[0]]
    for run, sel in zip(runs, per_run, strict=True):
        if [r.get("case_id", r["index"]) for r in sel] != keys:
            raise ValueError(f"{run.run_dir}: cases differ from the first seed")
    victim = [r["victim"] for r in per_run[0]]
    mismatch = sum(any(sel[i]["victim"] != victim[i] for sel in per_run) for i in range(len(victim)))
    return Aligned(
        case_ids=keys,
        rows=per_run[0],
        victim=victim,
        preds=[[r["proxy"] for r in sel] for sel in per_run],
        seeds=[r.seed for r in runs],
        victim_mismatch=mismatch,
    )


def shared_index_ci(
    gold: Sequence[str],
    preds_by_seed: Sequence[Sequence[str]],
    *,
    clusters: Sequence[Any] | None = None,
    n_boot: int = 10_000,
    seed: int = 2027,
) -> list[float]:
    """95% bootstrap interval for seed-averaged BA with one shared resample per draw.

    ``clusters`` (e.g. combination ids) resamples whole clusters instead of cases,
    which is the right unit when cases within a combination share label and prediction.
    """
    g = np.array([x == POSITIVE for x in gold])
    p = np.array([[x == POSITIVE for x in ps] for ps in preds_by_seed])
    rng = np.random.default_rng(seed)
    if clusters is None:
        groups = [np.array([i]) for i in range(len(g))]
    else:
        index: dict[Any, list[int]] = {}
        for i, c in enumerate(clusters):
            index.setdefault(c, []).append(i)
        groups = [np.array(v) for v in index.values()]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        gi = g[idx]
        if gi.all() or (~gi).all():
            continue
        pi = p[:, idx]
        ba = 0.5 * (pi[:, gi].mean(axis=1) + (~pi[:, ~gi]).mean(axis=1))
        out.append(float(ba.mean()))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def seed_summary(victim: Sequence[str], preds_by_seed: Sequence[Sequence[str]]) -> dict[str, float]:
    """Three-seed summary; std uses ddof=1 as in the paper's tables (recompute_balanced_metrics)."""
    per = [binary_metrics(victim, p) for p in preds_by_seed]
    ba = np.array([m["BA"] for m in per])
    sd = float(ba.std(ddof=1)) if len(ba) > 1 else 0.0
    return {
        "BA_mean": round(float(ba.mean()), 3),
        "BA_std": round(sd, 3),
        "BA_lo": round(float(ba.mean()) - sd, 3),
        "agr_mean": round(float(np.mean([m["agr"] for m in per])), 3),
        "recA_mean": round(float(np.mean([m["recA"] for m in per])), 3),
        "BA_per_seed": [round(float(x), 3) for x in ba],
    }
