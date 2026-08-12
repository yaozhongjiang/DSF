from __future__ import annotations

from typing import Any

from .hf_backend import HFBackend, HFBackendConfig
from .interfaces import LanguageModelBackend
from .toy_backend import ToyBackend, ToyBackendConfig


def build_backend(config: dict[str, Any]) -> LanguageModelBackend:
    backend = config.get("backend", "toy")
    values = {key: value for key, value in config.items() if key != "backend"}
    if backend == "toy":
        return ToyBackend(ToyBackendConfig(**values))
    if backend == "hf":
        randomize = bool(values.pop("randomize_adapter", False))
        adapter_seed = int(values.pop("adapter_seed", 1234))
        adapter_scale = float(values.pop("adapter_scale", 1.0))
        if "target_modules" in values and isinstance(values["target_modules"], list):
            values["target_modules"] = tuple(values["target_modules"])
        model = HFBackend(HFBackendConfig(**values))
        if randomize:
            model.randomize_adapter(adapter_seed, adapter_scale)
        return model
    raise ValueError(f"Unknown backend: {backend}")
