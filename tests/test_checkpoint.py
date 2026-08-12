from pathlib import Path

import torch

from lorasteer.utils.checkpoint import CheckpointManager, RunState


def test_checkpoint_roundtrip(tmp_path: Path):
    manager = CheckpointManager(tmp_path, "abc")
    state = RunState(stage="fit", step=7, victim_calls=12, extra={"fit_batch": 3})
    manager.save(state, {"tensor": torch.arange(4)})
    loaded = manager.load_latest()
    assert loaded is not None
    recovered, payload = loaded
    assert recovered.stage == "fit"
    assert recovered.step == 7
    assert recovered.extra["fit_batch"] == 3
    assert torch.equal(payload["tensor"], torch.arange(4))
