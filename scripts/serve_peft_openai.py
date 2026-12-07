#!/usr/bin/env python3
"""Author-owned OpenAI-compatible score endpoint over a PEFT LoRA.

Serves POST /v1/chat/completions with next-token top_logprobs so the hosted
oracle can extract a real base+adapter victim through the same API surface as a
deployed score-bearing service. Intended for CREATE / local owned stacks only.
"""
from __future__ import annotations

import argparse
import logging
import time
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger("serve_peft_openai")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = 1
    temperature: float = 0.0
    logprobs: bool = True
    top_logprobs: int = 5
    stream: bool = False


def build_app(
    *,
    base_model: str,
    adapter_path: str | None,
    device: str,
    dtype: str,
    served_model_id: str,
) -> FastAPI:
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Right padding matches corrected last-token scoring used in the paper stack.
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map=None,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.to(device)
    model.eval()

    app = FastAPI(title="lorasteer-peft-openai")
    state: dict[str, Any] = {"calls": 0, "latencies": []}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "model": served_model_id,
            "calls": state["calls"],
            "adapter": adapter_path,
            "base": base_model,
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": served_model_id, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest) -> dict[str, Any]:
        if req.stream:
            raise HTTPException(400, "stream not supported")
        if not req.messages:
            raise HTTPException(400, "messages required")
        prompt = req.messages[-1].content
        top_k = max(1, int(req.top_logprobs))
        t0 = time.perf_counter()
        enc = tok(prompt, return_tensors="pt", add_special_tokens=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
            logp = torch.log_softmax(logits, dim=-1)
            values, indices = torch.topk(logp, k=min(top_k, logp.numel()))
        entries = []
        for score, tid in zip(values.tolist(), indices.tolist(), strict=True):
            piece = tok.convert_ids_to_tokens(int(tid))
            # Prefer decoded single-token text for oracle tokenizer remapping.
            text = tok.decode([int(tid)], skip_special_tokens=False)
            entries.append({"token": text, "logprob": float(score), "token_id": int(tid), "bytes": None, "raw": piece})
        latency = time.perf_counter() - t0
        state["calls"] += 1
        state["latencies"].append(latency)
        winner = entries[0]["token"]
        return {
            "id": f"chatcmpl-peft-{state['calls']}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": winner},
                    "finish_reason": "length",
                    "logprobs": {
                        "content": [
                            {
                                "token": winner,
                                "logprob": entries[0]["logprob"],
                                "top_logprobs": entries,
                                "bytes": None,
                            }
                        ]
                    },
                }
            ],
            "usage": {"prompt_tokens": int(enc["input_ids"].numel()), "completion_tokens": 1, "total_tokens": int(enc["input_ids"].numel()) + 1},
            "lorasteer_meta": {"latency_seconds": latency, "calls": state["calls"]},
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--served-model-id", default="owned-peft")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    app = build_app(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        device=args.device,
        dtype=args.dtype,
        served_model_id=args.served_model_id,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
