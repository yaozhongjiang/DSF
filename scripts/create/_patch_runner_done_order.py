#!/usr/bin/env python3
"""Reorder runner cleanup to after mark_done (cluster hotfix helper)."""
from __future__ import annotations

import os
from pathlib import Path

CANDIDATES = [
    *( [Path(os.environ["CREATE_BASE"]) / "repo/src/lorasteer/experiments/runner.py"] if os.environ.get("CREATE_BASE") else [] ),
    Path.home() / "lorasteer_ndss/src/lorasteer/experiments/runner.py",
    Path(__file__).resolve().parents[2] / "src/lorasteer/experiments/runner.py",
]

OLD = '''    task_cfg = config.get("task_evaluation")
    if task_cfg and task_cfg.get("enabled", False):
        task_metrics = evaluate_task(victim, proxy, task_cfg, base=AdapterDisabledView(victim))
        state.metrics.update(task_metrics)
        atomic_write_json(run_dir / "task_metrics.json", task_metrics)

    # Drop heavy on-disk artifacts after evaluation unless explicitly retained.
    # dual_fuse_artifact.pt / metrics JSON are enough for offline re-scoring.
    if not keep_proxy:
        for dirname in ("proxy_adapter", "checkpoints"):
            path = run_dir / dirname
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        oracle_db = run_dir / "oracle.sqlite"
        if oracle_db.exists():
            try:
                oracle_db.unlink()
            except OSError:
                pass
        for path in run_dir.glob("*.pt"):
            if path.name in {"dual_fuse_artifact.pt", "spwr_pf_artifact.pt", "spwr_pf_tk_artifact.pt"}:
                continue
            if path.name.endswith("_artifact.pt"):
                continue
            try:
                path.unlink()
            except OSError:
                pass

    defense_metrics: dict[str, Any] = {}
    if isinstance(raw_oracle, BEADOracle):
        defense_metrics = {
            "risk_mean": sum(raw_oracle.risk_trace) / max(1, len(raw_oracle.risk_trace)),
            "risk_max": max(raw_oracle.risk_trace, default=0.0),
            "escalations": raw_oracle.escalations,
            "low_information_fraction": sum(value == 2 for value in raw_oracle.state_trace)
            / max(1, len(raw_oracle.state_trace)),
        }
        atomic_write_json(run_dir / "defense_metrics.json", defense_metrics)
        state.metrics.update({f"defense_{key}": value for key, value in defense_metrics.items()})

    # Never persist DONE for NaN / collapsed evaluations — those previously
    # poisoned aggregation (e.g. core lorasteer-spwr seed 42).
    top1 = state.metrics.get("top1")
    raw = state.metrics.get("raw_mse")
    top10 = state.metrics.get("top10_overlap")
    bad = (
        raw is None
        or (isinstance(raw, float) and (raw != raw))  # NaN
        or (top1 == 0.0 and isinstance(top10, float) and top10 < 0.05)
    )
    if bad:
        logger.error("Refusing DONE for non-finite/collapsed metrics: %s", state.metrics)
        raise RuntimeError(f"Refusing to mark DONE for {run_id}: non-finite or collapsed metrics")
    checkpoint.mark_done(state)
    logger.info("Completed %s: %s", run_id, json.dumps(summary.mean, sort_keys=True))
    return run_dir
'''

NEW = '''    task_cfg = config.get("task_evaluation")
    if task_cfg and task_cfg.get("enabled", False):
        task_metrics = evaluate_task(victim, proxy, task_cfg, base=AdapterDisabledView(victim))
        state.metrics.update(task_metrics)
        atomic_write_json(run_dir / "task_metrics.json", task_metrics)

    defense_metrics: dict[str, Any] = {}
    if isinstance(raw_oracle, BEADOracle):
        defense_metrics = {
            "risk_mean": sum(raw_oracle.risk_trace) / max(1, len(raw_oracle.risk_trace)),
            "risk_max": max(raw_oracle.risk_trace, default=0.0),
            "escalations": raw_oracle.escalations,
            "low_information_fraction": sum(value == 2 for value in raw_oracle.state_trace)
            / max(1, len(raw_oracle.state_trace)),
        }
        atomic_write_json(run_dir / "defense_metrics.json", defense_metrics)
        state.metrics.update({f"defense_{key}": value for key, value in defense_metrics.items()})

    # Never persist DONE for NaN / collapsed evaluations — those previously
    # poisoned aggregation (e.g. core lorasteer-spwr seed 42).
    top1 = state.metrics.get("top1")
    raw = state.metrics.get("raw_mse")
    top10 = state.metrics.get("top10_overlap")
    bad = (
        raw is None
        or (isinstance(raw, float) and (raw != raw))  # NaN
        or (top1 == 0.0 and isinstance(top10, float) and top10 < 0.05)
    )
    if bad:
        logger.error("Refusing DONE for non-finite/collapsed metrics: %s", state.metrics)
        raise RuntimeError(f"Refusing to mark DONE for {run_id}: non-finite or collapsed metrics")
    # Mark DONE *before* deleting checkpoints/; otherwise final checkpoint save
    # races with cleanup and fails with FileNotFoundError after metrics are written.
    checkpoint.mark_done(state)

    # Drop heavy on-disk artifacts after DONE unless explicitly retained.
    # dual_fuse_artifact.pt / metrics JSON are enough for offline re-scoring.
    if not keep_proxy:
        for dirname in ("proxy_adapter", "checkpoints"):
            path = run_dir / dirname
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
        oracle_db = run_dir / "oracle.sqlite"
        if oracle_db.exists():
            try:
                oracle_db.unlink()
            except OSError:
                pass
        for path in run_dir.glob("*.pt"):
            if path.name in {"dual_fuse_artifact.pt", "spwr_pf_artifact.pt", "spwr_pf_tk_artifact.pt"}:
                continue
            if path.name.endswith("_artifact.pt"):
                continue
            try:
                path.unlink()
            except OSError:
                pass

    logger.info("Completed %s: %s", run_id, json.dumps(summary.mean, sort_keys=True))
    return run_dir
'''


def main() -> None:
    for path in CANDIDATES:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if OLD not in text:
            print("skip (pattern missing):", path)
            continue
        path.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
        print("patched", path)
        return
    raise SystemExit("runner.py not found or pattern missing")


if __name__ == "__main__":
    main()
