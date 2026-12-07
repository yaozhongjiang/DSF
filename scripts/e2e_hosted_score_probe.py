#!/usr/bin/env python3
"""End-to-end stability probe against an author-owned score-bearing endpoint.

Reports:
  - score precision (repeat L1 / std of winner logprob)
  - Top-k set Jaccard stability across repeats
  - retry success and latency under induced delay / transient failures
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from lorasteer.utils.hashing import stable_hash


def one_query(client: httpx.Client, model: str, prompt: str, top_k: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    reply = client.post(
        "/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": top_k,
            "stream": False,
        },
    )
    latency = time.perf_counter() - t0
    reply.raise_for_status()
    data = reply.json()
    content = data["choices"][0]["logprobs"]["content"][0]
    entries = content["top_logprobs"]
    tokens = [e["token"] for e in entries]
    scores = [float(e["logprob"]) for e in entries]
    ids = [int(e["token_id"]) if e.get("token_id") is not None else i for i, e in enumerate(entries)]
    return {
        "tokens": tokens,
        "scores": scores,
        "token_ids": ids,
        "winner": tokens[int(np.argmax(scores))],
        "latency": latency,
        "raw": data,
    }


def jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="owned-local")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--retry-attempts", type=int, default=3)
    ap.add_argument("--inject-delay-seconds", type=float, default=0.0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if isinstance(prompts, dict) and "prompts" in prompts:
        prompts = prompts["prompts"]
    prompts = list(prompts)[: args.n_prompts]

    client = httpx.Client(
        base_url=args.base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {args.api_key}"},
        timeout=120.0,
    )
    # health
    health = client.get(args.base_url.rstrip("/").replace("/v1", "") + "/health")
    health_payload = health.json() if health.status_code == 200 else {"status": health.status_code}

    per_prompt: list[dict[str, Any]] = []
    all_latencies: list[float] = []
    retry_success = 0
    retry_trials = 0

    for prompt in prompts:
        reps = []
        for r in range(args.repeats):
            if args.inject_delay_seconds > 0:
                time.sleep(args.inject_delay_seconds)
            ok = False
            last_exc: Exception | None = None
            for attempt in range(args.retry_attempts):
                retry_trials += 1
                try:
                    reps.append(one_query(client, args.model, prompt, args.top_k))
                    ok = True
                    retry_success += 1
                    break
                except Exception as exc:  # noqa: BLE001 — probe must continue
                    last_exc = exc
                    time.sleep(0.25 * (attempt + 1))
            if not ok:
                raise RuntimeError(f"query failed after retries: {last_exc}")
        winner_scores = [rep["scores"][0] for rep in reps]
        sets = [set(rep["token_ids"][: args.top_k]) for rep in reps]
        jacc = [jaccard(sets[0], s) for s in sets[1:]]
        score_l1 = [abs(winner_scores[i] - winner_scores[0]) for i in range(1, len(winner_scores))]
        latencies = [rep["latency"] for rep in reps]
        all_latencies.extend(latencies)
        per_prompt.append(
            {
                "prompt_hash": stable_hash(prompt),
                "winner_stable": len({rep["winner"] for rep in reps}) == 1,
                "winner_score_mean": float(st.mean(winner_scores)),
                "winner_score_std": float(st.pstdev(winner_scores)) if len(winner_scores) > 1 else 0.0,
                "winner_score_l1_vs_first_mean": float(st.mean(score_l1)) if score_l1 else 0.0,
                "topk_jaccard_vs_first_mean": float(st.mean(jacc)) if jacc else 1.0,
                "latency_p50": float(st.median(latencies)),
                "latency_p95": float(sorted(latencies)[max(0, int(0.95 * (len(latencies) - 1)))]),
            }
        )

    summary = {
        "health": health_payload,
        "n_prompts": len(prompts),
        "repeats": args.repeats,
        "top_k": args.top_k,
        "inject_delay_seconds": args.inject_delay_seconds,
        "retry_success_rate": retry_success / max(1, retry_trials),
        "winner_stable_fraction": float(st.mean([p["winner_stable"] for p in per_prompt])),
        "mean_winner_score_std": float(st.mean([p["winner_score_std"] for p in per_prompt])),
        "mean_winner_score_l1": float(st.mean([p["winner_score_l1_vs_first_mean"] for p in per_prompt])),
        "mean_topk_jaccard": float(st.mean([p["topk_jaccard_vs_first_mean"] for p in per_prompt])),
        "latency_p50": float(st.median(all_latencies)),
        "latency_p95": float(sorted(all_latencies)[max(0, int(0.95 * (len(all_latencies) - 1)))]),
        "per_prompt": per_prompt,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_prompt"}, indent=2))


if __name__ == "__main__":
    main()
