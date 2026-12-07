#!/usr/bin/env python3
"""Expand all primary paper suites into a single Slurm-array config directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lorasteer.config import save_yaml
from lorasteer.experiments.suite import expand_suite

PRIMARY_SUITES = [
    "configs/suites/paper_init_hf.yaml",
    "configs/suites/paper_probe_budget_hf.yaml",
    "configs/suites/paper_core_hf.yaml",
    "configs/suites/paper_locked_hf.yaml",
    "configs/suites/paper_budget_split_hf.yaml",
    "configs/suites/paper_rank_exposure_hf.yaml",
    "configs/suites/paper_cross_base_hf.yaml",
    "configs/suites/paper_real_adapters_hf.yaml",
    "configs/suites/paper_bead_hf.yaml",
    "configs/suites/paper_static_defenses_hf.yaml",
    "configs/suites/paper_network_hf.yaml",
    "configs/suites/paper_negative_hf.yaml",
    "configs/suites/paper_prompt_robustness_hf.yaml",
    "configs/suites/paper_decoding_robustness_hf.yaml",
    "configs/suites/paper_delta_calibration_hf.yaml",
]

OPTIONAL_SUITES = [
    "configs/suites/paper_scale_optional_hf.yaml",
    "configs/suites/paper_dp_optional_hf.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    output_root = args.output_root.resolve()
    expanded = output_root / "expanded_configs"
    expanded.mkdir(parents=True, exist_ok=True)

    suites = list(PRIMARY_SUITES)
    if args.include_optional:
        suites.extend(OPTIONAL_SUITES)

    index = 0
    manifest: list[dict[str, object]] = []
    for suite_rel in suites:
        suite_path = repo / suite_rel
        configs = expand_suite(suite_path)
        for config in configs:
            path = expanded / f"run-{index:04d}.yaml"
            save_yaml(config, path)
            manifest.append(
                {
                    "index": index,
                    "suite": suite_rel,
                    "name": config.get("name"),
                    "seed": config.get("seed"),
                    "config": str(path),
                }
            )
            index += 1

    manifest_path = output_root / "array_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {index} configs under {expanded}")
    print(f"Manifest: {manifest_path}")
    print(f"SLURM_ARRAY_TASK_ID range: 0-{index - 1}")


if __name__ == "__main__":
    main()
