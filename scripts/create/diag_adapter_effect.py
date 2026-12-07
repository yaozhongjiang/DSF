#!/usr/bin/env python3
"""Does a saved victim adapter change the model? SFT loss with the adapter on vs off on training
examples, and greedy continuations for a few prompts."""
from __future__ import annotations

import argparse
import json

import torch

from lorasteer.models.factory import build_backend


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--victim-adapter", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()
    be = build_backend({
        "backend": "hf", "model_name_or_path": args.model, "device": "cuda:0", "dtype": args.dtype,
        "rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"],
        "trainable": False, "adapter_path": args.victim_adapter, "randomize_adapter": False, "max_length": 384,
    })
    tok, model = be.tokenizer, be.model
    print("active adapters", getattr(model, "active_adapters", None), "peft_config",
          {k: (v.r, sorted(v.target_modules)) for k, v in model.peft_config.items()})
    exs = [json.loads(line) for line in open(args.train_jsonl)][: args.n]

    def loss_and_gen(ex):
        p = tok(ex["prompt"], return_tensors="pt").to("cuda:0")
        full = tok(ex["prompt"] + " " + ex["response"], return_tensors="pt").to("cuda:0")
        labels = full.input_ids.clone()
        labels[:, : p.input_ids.shape[1]] = -100
        with torch.no_grad():
            loss = model(**full, labels=labels).loss.item()
            out = model.generate(**p, max_new_tokens=4, do_sample=False)
        return loss, tok.decode(out[0, p.input_ids.shape[1]:], skip_special_tokens=True)

    on = [loss_and_gen(e) for e in exs]
    with model.disable_adapter():
        off = [loss_and_gen(e) for e in exs]
    for e, a, b in list(zip(exs, on, off))[:10]:
        print(repr(e["response"]), "| on", round(a[0], 3), repr(a[1]), "| off", round(b[0], 3), repr(b[1]))
    print("mean loss on", sum(a[0] for a in on) / len(on), "off", sum(b[0] for b in off) / len(off))


if __name__ == "__main__":
    main()
