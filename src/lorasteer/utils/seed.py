from __future__ import annotations

import base64
import pickle
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def _pack(value: Any) -> str:
    return base64.b64encode(pickle.dumps(value)).decode("ascii")


def _unpack(value: str) -> Any:
    return pickle.loads(base64.b64decode(value.encode("ascii")))


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": _pack(random.getstate()),
        "numpy": _pack(np.random.get_state()),
        "torch": torch.get_rng_state().cpu().tolist(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [item.cpu().tolist() for item in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(_unpack(state["python"]))
    np.random.set_state(_unpack(state["numpy"]))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(
            [torch.tensor(item, dtype=torch.uint8, device="cpu") for item in state["cuda"]]
        )
