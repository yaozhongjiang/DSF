from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

from lorasteer.config import apply_overrides, deep_merge, load_yaml, save_yaml


def _flatten_matrix(matrix: dict[str, list[Any]]) -> Iterator[list[str]]:
    keys = list(matrix)
    values = [matrix[key] for key in keys]
    for combination in itertools.product(*values):
        yield [f"{key}={json.dumps(value)}" for key, value in zip(keys, combination, strict=True)]


def expand_suite(path: str | Path) -> list[dict[str, Any]]:
    suite_path = Path(path)
    suite = load_yaml(suite_path)
    defaults = suite.get("defaults", {})
    if suite.get("defaults_config"):
        defaults = deep_merge(load_yaml(suite_path.parent / suite["defaults_config"]), defaults)
    experiments: list[dict[str, Any]] = []
    for entry in suite.get("experiments", []):
        base = deep_merge(defaults, load_yaml(suite_path.parent / entry["config"]))
        base = apply_overrides(base, entry.get("overrides", []))
        matrix = entry.get("matrix", {})
        combinations = list(_flatten_matrix(matrix)) if matrix else [[]]
        for overrides in combinations:
            config = apply_overrides(base, overrides)
            experiments.append(config)
    return experiments


def run_suite(
    path: str | Path,
    output_root: str | Path,
    *,
    keep_going: bool = False,
    dry_run: bool = False,
    overrides: list[str] | None = None,
) -> None:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    expanded_dir = output_root / "expanded_configs"
    expanded_dir.mkdir(exist_ok=True)
    configs = expand_suite(path)
    global_overrides = list(overrides or [])
    for index, config in enumerate(configs):
        if global_overrides:
            config = apply_overrides(config, global_overrides)
        config_path = expanded_dir / f"run-{index:04d}.yaml"
        save_yaml(config, config_path)
        command = [
            sys.executable,
            "-m",
            "lorasteer.cli",
            "run",
            "--config",
            str(config_path),
            "--output-root",
            str(output_root),
        ]
        print(" ".join(command), flush=True)
        if dry_run:
            continue
        result = subprocess.run(command, check=False)
        if result.returncode != 0 and not keep_going:
            raise SystemExit(result.returncode)
