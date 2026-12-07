"""Guard: loaded PEFT checkpoints must not be clobbered by randomize_adapter."""
from __future__ import annotations

from unittest.mock import MagicMock, patch


def test_randomize_skipped_when_adapter_path_set():
    fake_model = MagicMock()
    with patch("lorasteer.models.factory.HFBackend", return_value=fake_model) as _:
        with patch("lorasteer.models.factory.HFBackendConfig", side_effect=lambda **kw: kw):
            from lorasteer.models.factory import build_backend

            build_backend(
                {
                    "backend": "hf",
                    "model_name_or_path": "dummy",
                    "adapter_path": "/tmp/adapter",
                    "randomize_adapter": True,
                    "adapter_seed": 1234,
                    "adapter_scale": 0.7,
                    "device": "cpu",
                    "rank": 8,
                    "alpha": 16,
                    "dropout": 0.0,
                    "target_modules": ["q_proj", "v_proj"],
                    "trainable": False,
                }
            )
    fake_model.randomize_adapter.assert_not_called()


def test_randomize_runs_without_adapter_path():
    fake_model = MagicMock()
    with patch("lorasteer.models.factory.HFBackend", return_value=fake_model):
        with patch("lorasteer.models.factory.HFBackendConfig", side_effect=lambda **kw: kw):
            from lorasteer.models.factory import build_backend

            build_backend(
                {
                    "backend": "hf",
                    "model_name_or_path": "dummy",
                    "randomize_adapter": True,
                    "adapter_seed": 99,
                    "adapter_scale": 0.5,
                    "device": "cpu",
                    "rank": 8,
                    "alpha": 16,
                    "dropout": 0.0,
                    "target_modules": ["q_proj", "v_proj"],
                    "trainable": True,
                }
            )
    fake_model.randomize_adapter.assert_called_once_with(99, 0.5)
