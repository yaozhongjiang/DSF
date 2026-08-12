from __future__ import annotations

import argparse
import json
from pathlib import Path

from lorasteer.config import apply_overrides, load_yaml
from lorasteer.data.prompts import ensure_prompt_files
from lorasteer.experiments.aggregate import aggregate_runs
from lorasteer.experiments.runner import run_experiment
from lorasteer.experiments.suite import run_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lorasteer")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run or resume one experiment")
    run.add_argument("--config", required=True)
    run.add_argument("--output-root")
    run.add_argument("--set", action="append", default=[], dest="overrides")
    run.add_argument("--verbose", action="store_true")

    suite = sub.add_parser("suite", help="Run a matrix of paper experiments")
    suite.add_argument("--suite", required=True)
    suite.add_argument("--output-root", required=True)
    suite.add_argument("--keep-going", action="store_true")
    suite.add_argument("--dry-run", action="store_true")
    suite.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        help="Global override applied to every expanded config (e.g. model.proxy.device=\\\"cuda:0\\\")",
    )

    aggregate = sub.add_parser("aggregate", help="Aggregate completed runs")
    aggregate.add_argument("--output-root", required=True)

    prompts = sub.add_parser("prepare-prompts", help="Materialize train/dev/locked prompt files")
    prompts.add_argument("--root", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        config = apply_overrides(load_yaml(args.config), args.overrides)
        path = run_experiment(config, output_root=args.output_root, verbose=args.verbose)
        print(path)
    elif args.command == "suite":
        run_suite(
            args.suite,
            args.output_root,
            keep_going=args.keep_going,
            dry_run=args.dry_run,
            overrides=args.overrides,
        )
    elif args.command == "aggregate":
        frame = aggregate_runs(args.output_root)
        print(frame.to_string(index=False) if not frame.empty else "No completed runs")
    elif args.command == "prepare-prompts":
        paths = ensure_prompt_files(args.root)
        print(json.dumps({key: str(value) for key, value in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
