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
        # Never clobber a loaded PEFT checkpoint with synthetic delta noise.
        # Hosted e2e previously hit Top-1≈0.005 because hf_base left
        # randomize_adapter=true while adapter_path pointed at controlled_sft;
        # HTTP served the real adapter, local eval victim was re-randomized.
        adapter_path = values.get("adapter_path")
        model = HFBackend(HFBackendConfig(**values))
        if randomize and not adapter_path:
            model.randomize_adapter(adapter_seed, adapter_scale)
        return model
    raise ValueError(f"Unknown backend: {backend}")
