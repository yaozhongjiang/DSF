#!/usr/bin/env python3
"""(c1) Align HTTP top-logprobs with local PEFT next-token scores.

Prints a human-auditable report for the first N prompts. Exit non-zero if
winner-token mismatch rate exceeds --max-mismatch-rate.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import httpx
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def local_topk(model, tok, prompt: str, device: str, k: int):
    enc = tok(prompt, return_tensors="pt", add_special_tokens=True)
    enc = {k_: v.to(device) for k_, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        values, indices = torch.topk(logp, k=k)
    out = []
    for score, tid in zip(values.tolist(), indices.tolist(), strict=True):
        out.append({"token_id": int(tid), "token": tok.decode([int(tid)]), "logprob": float(score)})
    return out


def http_topk(client: httpx.Client, model_id: str, prompt: str, k: int):
    reply = client.post(
        "/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": k,
            "stream": False,
        },
    )
    reply.raise_for_status()
    content = reply.json()["choices"][0]["logprobs"]["content"][0]
    return content["top_logprobs"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--api-key", default="owned-local")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-mismatch-rate", type=float, default=0.0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if isinstance(prompts, dict) and "prompts" in prompts:
        prompts = prompts["prompts"]
    prompts = list(prompts)[: args.n]

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.to(args.device).eval()

    client = httpx.Client(
        base_url=args.base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {args.api_key}"},
        timeout=120.0,
    )

    rows = []
    mismatches = 0
    for prompt in prompts:
        loc = local_topk(model, tok, prompt, args.device, args.top_k)
        http = http_topk(client, args.model_id, prompt, args.top_k)
        http_norm = []
        for item in http:
            tid = item.get("token_id")
            token = item["token"]
            if tid is None:
                ids = tok.encode(token, add_special_tokens=False)
                tid = int(ids[0]) if len(ids) == 1 else None
            http_norm.append({"token_id": tid, "token": token, "logprob": float(item["logprob"])})
        loc_win = loc[0]["token_id"]
        http_win = http_norm[0]["token_id"]
        ok = loc_win == http_win
        if not ok:
            mismatches += 1
        rows.append(
            {
                "prompt_prefix": prompt[:80].replace("\n", "\\n"),
                "local_top": loc[:5],
                "http_top": http_norm[:5],
                "winner_match": ok,
            }
        )
        print(
            f"{'OK' if ok else 'MISMATCH'} local={loc[0]['token']!r}/{loc_win} "
            f"http={http_norm[0]['token']!r}/{http_win}"
        )

    rate = mismatches / max(1, len(rows))
    report = {
        "n": len(rows),
        "mismatch_rate": rate,
        "authorized": os.environ.get("LORASTEER_AUTHORIZED_ENDPOINT") == "1",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n", "mismatch_rate")}, indent=2))
    if rate > args.max_mismatch_rate:
        raise SystemExit(f"winner mismatch rate {rate:.3f} > {args.max_mismatch_rate}")


if __name__ == "__main__":
    main()
