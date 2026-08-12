from pathlib import Path

from lorasteer.models.toy_backend import ToyBackend, ToyBackendConfig
from lorasteer.oracle.budgeted import BudgetedCachedOracle
from lorasteer.oracle.cache import SQLiteOracleStore
from lorasteer.oracle.local import LocalModelOracle


def test_cache_reuses_logical_query(tmp_path: Path):
    model = ToyBackend(ToyBackendConfig(randomize_adapter=True))
    local = LocalModelOracle(model, top_k=5)
    store = SQLiteOracleStore(tmp_path / "cache.sqlite", "run", budget=2)
    oracle = BudgetedCachedOracle(local, store, {"top_k": 5})
    first = oracle.query(["hello"], logical_ids=["q0"])[0]
    second = oracle.query(["hello"], logical_ids=["q0"])[0]
    assert oracle.calls == 1
    assert first.winner_id == second.winner_id
    assert local.calls == 1
