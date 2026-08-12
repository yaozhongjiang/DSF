from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from .base import ScoreOracle
from .types import OracleResponse


class OpenAICompatibleOwnedEndpointOracle(ScoreOracle):
    """Optional adapter for an author-owned OpenAI-compatible endpoint.

    Safety gate: this class refuses to run unless the operator explicitly confirms
    ownership/authorization using both the constructor flag and environment variable
    LORASTEER_AUTHORIZED_ENDPOINT=1. No provider URL is embedded in the artifact.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        top_k: int,
        acknowledge_owned_endpoint: bool,
        timeout_seconds: float = 60.0,
        tokenizer=None,
    ):
        if not acknowledge_owned_endpoint or os.environ.get("LORASTEER_AUTHORIZED_ENDPOINT") != "1":
            raise PermissionError(
                "Hosted experiments are restricted to an author-owned/authorized endpoint. "
                "Set LORASTEER_AUTHORIZED_ENDPOINT=1 and pass acknowledge_owned_endpoint=true."
            )
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("Install hosted extras: pip install -e '.[hosted]'") from exc
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
        )
        self.model = model
        self.top_k = top_k
        self.tokenizer = tokenizer
        self._calls = 0

    @property
    def calls(self) -> int:
        return self._calls

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        del logical_ids
        responses: list[OracleResponse] = []
        for prompt in prompts:
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": self.top_k,
                "stream": False,
            }
            reply = self.client.post("/chat/completions", json=payload)
            reply.raise_for_status()
            data = reply.json()
            content = data["choices"][0]["logprobs"]["content"][0]
            entries = content["top_logprobs"]
            token_texts = [item["token"] for item in entries]
            ids: list[int] = []
            kept_scores: list[float] = []
            kept_tokens: list[str] = []
            for index, item in enumerate(entries):
                if item.get("token_id") is not None:
                    mapped = int(item["token_id"])
                elif self.tokenizer is not None:
                    encoded = self.tokenizer.encode(item["token"], add_special_tokens=False)
                    if len(encoded) != 1:
                        continue
                    mapped = int(encoded[0])
                else:
                    mapped = index
                ids.append(mapped)
                kept_scores.append(float(item["logprob"]))
                kept_tokens.append(item["token"])
            token_ids = np.asarray(ids, dtype=np.int64)
            scores = np.asarray(kept_scores, dtype=np.float32)
            token_texts = kept_tokens
            if token_ids.size == 0:
                raise RuntimeError("Hosted endpoint returned no single-token candidates")
            winner = int(token_ids[int(np.argmax(scores))])
            responses.append(
                OracleResponse(
                    prompt=prompt,
                    token_ids=token_ids,
                    scores=scores,
                    winner_id=winner,
                    generated_text=token_texts[int(np.argmax(scores))],
                    metadata={"hosted": True, "raw_tokens": token_texts},
                )
            )
            self._calls += 1
        return responses
