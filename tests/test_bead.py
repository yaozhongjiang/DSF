from lorasteer.defenses.bead import BEADConfig, BEADOracle
from lorasteer.models.toy_backend import ToyBackend, ToyBackendConfig
from lorasteer.oracle.local import LocalModelOracle


def test_bead_escalates_repetition():
    model = ToyBackend(ToyBackendConfig(randomize_adapter=True))
    oracle = BEADOracle(LocalModelOracle(model, top_k=20), BEADConfig())
    for _ in range(20):
        oracle.query(["repeat this exact prompt"])
    assert max(oracle.state_trace) >= 1
    assert oracle.escalations >= 1


def test_bead_volume_floor_forces_hardened():
    model = ToyBackend(ToyBackendConfig(randomize_adapter=True))
    cfg = BEADConfig(
        bias=-5.0,  # keep risk low so floors dominate
        enter_hardened=0.99,
        enter_low=0.999,
        force_hardened_after=5,
        force_low_after=0,
    )
    oracle = BEADOracle(LocalModelOracle(model, top_k=20), cfg)
    for i in range(8):
        oracle.query([f"unique prompt number {i} about widgets"])
    assert max(oracle.state_trace) >= 1
    assert oracle.state_trace[-1] >= 1
