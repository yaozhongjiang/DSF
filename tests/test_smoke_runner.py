from pathlib import Path

from lorasteer.config import load_yaml
from lorasteer.experiments.runner import run_experiment


def test_toy_run_and_rerun(tmp_path: Path):
    config = load_yaml(Path(__file__).parents[1] / "configs" / "experiments" / "base.yaml")
    config["name"] = "pytest-smoke"
    config["attack"]["total_budget"] = 32
    config["attack"]["probe_budget"] = 8
    config["attack"]["probe_directions"] = 2
    config["attack"]["train"]["epochs"] = 1
    config["attack"]["spwr"]["epochs"] = 1
    config["evaluation"]["split"] = "dev"
    first = run_experiment(config, output_root=tmp_path)
    second = run_experiment(config, output_root=tmp_path)
    assert first == second
    assert (first / "DONE.json").exists()
    assert (first / "per_prompt_metrics.csv").exists()
