#!/usr/bin/env python3
"""Diagnose a wide-exception victim: accuracy and predicted-label mix on rule vs exception cases,
on its evaluation set and on a sample of its own training set (fit vs generalization)."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from lorasteer.data.task_io import load_task_records
from lorasteer.evaluation.task_runner import _score_label_triangle
from lorasteer.models.factory import build_backend
from lorasteer.models.views import AdapterDisabledView


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--victim-adapter", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()
    victim = build_backend({
        "backend": "hf", "model_name_or_path": args.model, "device": "cuda:0", "dtype": args.dtype,
        "rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"],
        "trainable": False, "adapter_path": args.victim_adapter, "randomize_adapter": False, "max_length": 384,
    })
    train = [json.loads(line) for line in open(args.train_jsonl)]
    random.Random(0).shuffle(train)
    train_recs = []
    for t in train[: args.n_train]:
        m = t.get("metadata", {})
        train_recs.append({**m, "prompt": t["prompt"], "label": t["response"], "reference": t["response"]})
    report = {}
    for name, recs in (("eval", load_task_records(args.eval)), ("train", train_recs)):
        _, rows = _score_label_triangle(victim, victim, AdapterDisabledView(victim), recs, batch_size=4)
        for sub, keep in (("rule", lambda r: not r.get("exception")), ("exc", lambda r: bool(r.get("exception")))):
            idx = [i for i, r in enumerate(recs) if keep(r)]
            report[f"{name}_{sub}"] = {
                "n": len(idx),
                "acc": round(sum(rows[i]["victim"] == recs[i]["label"] for i in idx) / max(1, len(idx)), 4),
                "gold": dict(Counter(recs[i]["label"] for i in idx)),
                "pred": dict(Counter(rows[i]["victim"] for i in idx)),
                "confusion": dict(Counter(f"{recs[i]['label']}->{rows[i]['victim']}" for i in idx)),
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
