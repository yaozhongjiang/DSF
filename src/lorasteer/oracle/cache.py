from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .types import OracleResponse


def _jsonable(value: Any) -> Any:
    """Normalize nested values so sort_keys never sees mixed str/int dict keys."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def response_key(prompt: str, interface: dict[str, Any], nonce: str = "") -> str:
    raw = json.dumps(
        _jsonable({"prompt": prompt, "interface": interface, "nonce": nonce}),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _serialize(response: OracleResponse) -> bytes:
    buffer = io.BytesIO()
    payload = response.to_payload()
    metadata = json.dumps(payload.pop("metadata"), ensure_ascii=False)
    generated = payload.pop("generated_text") or ""
    full_logits = payload.pop("full_logits")
    if full_logits is None:
        full_logits = np.asarray([], dtype=np.float32)
    np.savez_compressed(buffer, metadata=metadata, generated=generated, full_logits=full_logits, **payload)
    return buffer.getvalue()


def _deserialize(blob: bytes) -> OracleResponse:
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        full_logits = data["full_logits"] if "full_logits" in data and data["full_logits"].size > 0 else None
        payload = {
            "prompt": str(data["prompt"].item()),
            "token_ids": data["token_ids"],
            "scores": data["scores"],
            "winner_id": int(data["winner_id"].item()),
            "generated_text": str(data["generated"].item()) or None,
            "full_logits": full_logits,
            "metadata": json.loads(str(data["metadata"].item())),
        }
    return OracleResponse.from_payload(payload)


class SQLiteOracleStore:
    """Persistent response cache and conservative logical-call ledger."""

    def __init__(self, path: str | Path, run_id: str, budget: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.budget = int(budget)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS responses(
                response_key TEXT PRIMARY KEY,
                payload BLOB NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS calls(
                run_id TEXT NOT NULL,
                logical_id TEXT NOT NULL,
                response_key TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(run_id, logical_id)
            );
            """
        )
        self._conn.commit()

    @property
    def calls(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM calls WHERE run_id=?", (self.run_id,)
        ).fetchone()
        return int(row[0])

    def reserve(self, logical_id: str, key: str) -> tuple[bool, OracleResponse | None]:
        """Return (needs_fetch, cached_response). Reservation consumes one logical call."""
        with self._lock:
            row = self._conn.execute(
                "SELECT response_key, status FROM calls WHERE run_id=? AND logical_id=?",
                (self.run_id, logical_id),
            ).fetchone()
            if row:
                cached = self.get_response(row[0])
                return cached is None, cached
            if self.calls >= self.budget:
                raise RuntimeError(f"Victim-call budget exhausted: {self.calls}/{self.budget}")
            self._conn.execute(
                "INSERT INTO calls(run_id, logical_id, response_key, status, attempts) VALUES(?,?,?,?,0)",
                (self.run_id, logical_id, key, "reserved"),
            )
            self._conn.commit()
            cached = self.get_response(key)
            if cached is not None:
                self._conn.execute(
                    "UPDATE calls SET status='completed', attempts=0, updated_at=CURRENT_TIMESTAMP WHERE run_id=? AND logical_id=?",
                    (self.run_id, logical_id),
                )
                self._conn.commit()
                return False, cached
            return True, None

    def get_response(self, key: str) -> OracleResponse | None:
        row = self._conn.execute(
            "SELECT payload FROM responses WHERE response_key=?", (key,)
        ).fetchone()
        return None if row is None else _deserialize(row[0])

    def complete(self, logical_id: str, key: str, response: OracleResponse) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses(response_key,payload) VALUES(?,?)",
                (key, sqlite3.Binary(_serialize(response))),
            )
            self._conn.execute(
                "UPDATE calls SET response_key=?,status='completed',attempts=attempts+1,error=NULL,updated_at=CURRENT_TIMESTAMP WHERE run_id=? AND logical_id=?",
                (key, self.run_id, logical_id),
            )
            self._conn.commit()

    def fail(self, logical_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE calls SET status='failed',attempts=attempts+1,error=?,updated_at=CURRENT_TIMESTAMP WHERE run_id=? AND logical_id=?",
                (error[:1000], self.run_id, logical_id),
            )
            self._conn.commit()
