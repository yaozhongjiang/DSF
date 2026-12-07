#!/usr/bin/env python3
"""Gate: private decision victim must beat the bare base on held-out labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lorasteer.data.task_io import load_task_records
from lorasteer.evaluation.task_runner import _score_label_triangle
from lorasteer.models.factory import build_backend
from lorasteer.models.views import AdapterDisabledView


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--victim-adapter", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--min-victim-acc", type=float, default=0.85)
    parser.add_argument("--max-base-victim-agree", type=float, default=0.65)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    records = load_task_records(args.records)
    victim = build_backend(
        {
            "backend": "hf",
            "model_name_or_path": args.model,
            "device": args.device,
            "dtype": args.dtype,
            "rank": 8,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "trainable": False,
            "adapter_path": args.victim_adapter,
            "randomize_adapter": False,
            "max_length": 384,
        }
    )
    scored = _score_label_triangle(
        victim, victim, AdapterDisabledView(victim), records, batch_size=args.batch_size
    )
    # API returns (metrics, per_prompt_rows); older call sites assumed a bare dict.
    metrics = scored[0] if isinstance(scored, tuple) else scored
    if not metrics:
        raise SystemExit(
            "Private-decision gate failed: empty score triangle "
            "(label tokens likely failed to map for this tokenizer)."
        )
    # When proxy==victim, PDA=1; we care about base/victim and victim accuracy.
    report = {
        "agreement_base_victim": metrics.get("agreement_base_victim"),
        "score_victim_label_accuracy": metrics.get("score_victim_label_accuracy"),
        "score_base_label_accuracy": metrics.get("score_base_label_accuracy"),
        "pass_victim_acc": float(metrics.get("score_victim_label_accuracy", 0)) >= args.min_victim_acc,
        "pass_base_gap": float(metrics.get("agreement_base_victim", 1)) <= args.max_base_victim_agree,
    }
    report["pass"] = bool(report["pass_victim_acc"] and report["pass_base_gap"])
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
    if not report["pass"]:
        raise SystemExit(
            f"Private-decision gate failed: victim_acc="
            f"{report['score_victim_label_accuracy']} (need>={args.min_victim_acc}), "
            f"U(B,V)={report['agreement_base_victim']} (need<={args.max_base_victim_agree})"
        )


if __name__ == "__main__":
    main()
