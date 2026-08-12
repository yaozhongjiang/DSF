from __future__ import annotations

from typing import Any, Sequence

from .base import ScoreOracle
from .cache import SQLiteOracleStore, response_key
from .types import OracleResponse


class BudgetedCachedOracle(ScoreOracle):
    def __init__(
        self,
        underlying: ScoreOracle,
        store: SQLiteOracleStore,
        interface_fingerprint: dict[str, Any],
    ):
        self.underlying = underlying
        self.store = store
        self.interface_fingerprint = interface_fingerprint

    @property
    def calls(self) -> int:
        return self.store.calls

    def query(self, prompts: Sequence[str], *, logical_ids: Sequence[str] | None = None) -> list[OracleResponse]:
        if logical_ids is None:
            logical_ids = [f"auto-{self.calls + index:08d}" for index in range(len(prompts))]
        if len(logical_ids) != len(prompts):
            raise ValueError("logical_ids and prompts must have the same length")
        results: list[OracleResponse | None] = [None] * len(prompts)
        fetch_indices: list[int] = []
        fetch_prompts: list[str] = []
        fetch_keys: list[str] = []
        for index, (prompt, logical_id) in enumerate(zip(prompts, logical_ids, strict=True)):
            key = response_key(prompt, self.interface_fingerprint)
            needs_fetch, cached = self.store.reserve(logical_id, key)
            if cached is not None:
                results[index] = cached
            elif needs_fetch:
                fetch_indices.append(index)
                fetch_prompts.append(prompt)
                fetch_keys.append(key)
        if fetch_prompts:
            try:
                fresh = self.underlying.query(fetch_prompts)
            except Exception as exc:
                for index in fetch_indices:
                    self.store.fail(logical_ids[index], repr(exc))
                raise
            for local_index, response, key in zip(fetch_indices, fresh, fetch_keys, strict=True):
                self.store.complete(logical_ids[local_index], key, response)
                results[local_index] = response
        if any(item is None for item in results):
            raise RuntimeError("Oracle failed to produce every response")
        return [item for item in results if item is not None]
