from __future__ import annotations

import os
import signal
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from .io import atomic_write_json, read_json
from .seed import capture_rng_state, restore_rng_state


@dataclass
class RunState:
    stage: str = "init"
    step: int = 0
    victim_calls: int = 0
    status: str = "running"
    metrics: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    rng: dict[str, Any] | None = None


class CheckpointManager:
    """Atomic, stage-aware checkpoints with signal-triggered saves."""

    def __init__(self, run_dir: str | Path, config_hash: str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.config_hash = config_hash
        self._save_callback: Callable[[], None] | None = None
        self._interrupted = False
        self._install_signal_handlers()

    def _install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: Any) -> None:
            self._interrupted = True
            # Do not serialize from inside a signal handler: the model may be under a
            # temporary antithetic perturbation. The last atomic minibatch/round
            # checkpoint remains valid and is used on resume.
            raise KeyboardInterrupt(f"Received signal {signum}; resume from last atomic checkpoint")

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    def register_save_callback(self, callback: Callable[[], None]) -> None:
        self._save_callback = callback

    def save(
        self,
        state: RunState,
        payload: dict[str, Any] | None = None,
        tag: str | None = None,
    ) -> Path:
        state.rng = capture_rng_state()
        serializable = {
            "config_hash": self.config_hash,
            "stage": state.stage,
            "step": state.step,
            "victim_calls": state.victim_calls,
            "status": state.status,
            "metrics": state.metrics,
            "extra": state.extra,
            "rng": state.rng,
        }
        atomic_write_json(self.state_path, serializable)
        tag = tag or f"{state.stage}-{state.step:06d}"
        target = self.ckpt_dir / f"{tag}.pt"
        fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", dir=target.parent)
        os.close(fd)
        try:
            torch.save({"state": serializable, "payload": payload or {}}, tmp_name)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        latest = self.ckpt_dir / "latest.pt"
        tmp_link = self.ckpt_dir / ".latest.tmp"
        try:
            if tmp_link.exists() or tmp_link.is_symlink():
                tmp_link.unlink()
            tmp_link.symlink_to(target.name)
            os.replace(tmp_link, latest)
        except OSError:
            torch.save({"state": serializable, "payload": payload or {}}, latest)
        # Resume only reads latest.pt; older step files would fill the quota.
        for old in self.ckpt_dir.glob("*.pt"):
            if old.name not in {target.name, "latest.pt"} and not old.is_symlink():
                try:
                    old.unlink()
                except OSError:
                    pass
        return target

    def load_latest(self, map_location: str | torch.device = "cpu") -> tuple[RunState, dict[str, Any]] | None:
        latest = self.ckpt_dir / "latest.pt"
        if not latest.exists():
            return None
        blob = torch.load(latest, map_location=map_location, weights_only=False)
        raw = blob["state"]
        if raw.get("config_hash") != self.config_hash:
            raise RuntimeError("Checkpoint config hash does not match current configuration")
        state = RunState(
            stage=raw["stage"],
            step=int(raw["step"]),
            victim_calls=int(raw["victim_calls"]),
            status=raw["status"],
            metrics=raw.get("metrics", {}),
            extra=raw.get("extra", {}),
            rng=raw.get("rng"),
        )
        if state.rng:
            restore_rng_state(state.rng)
        return state, blob.get("payload", {})

    def mark_done(self, state: RunState) -> None:
        state.status = "done"
        self.save(state, payload={}, tag="final")
        atomic_write_json(self.run_dir / "DONE.json", {"status": "done", "metrics": state.metrics})

    def is_done(self) -> bool:
        return (self.run_dir / "DONE.json").exists()

    def state_summary(self) -> dict[str, Any]:
        return read_json(self.state_path, default={})
