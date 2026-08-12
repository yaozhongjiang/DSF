#!/usr/bin/env python3
"""Validate that the release environment can run reproduction stages."""
from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import sys
from pathlib import Path


REQUIRED_CORE = ["torch", "numpy", "yaml", "pandas", "sklearn", "matplotlib"]
REQUIRED_HF = ["transformers", "peft", "datasets", "accelerate", "safetensors"]


def _ok(msg: str) -> None:
    print(f"[ok] {msg}")


def _fail(msg: str) -> None:
    print(f"[FAIL] {msg}")


def check_python() -> bool:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        _fail(f"Python >= 3.10 required, found {major}.{minor}")
        return False
    _ok(f"Python {major}.{minor}.{sys.version_info[2]} ({platform.platform()})")
    return True


def check_imports(names: list[str], label: str) -> bool:
    missing = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{name} ({exc})")
    if missing:
        _fail(f"{label} missing: {', '.join(missing)}")
        return False
    _ok(f"{label} imports")
    return True


def check_package() -> bool:
    try:
        import lorasteer  # noqa: F401
        from lorasteer.cli import main  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _fail(f"lorasteer package not importable: {exc}")
        return False
    _ok("lorasteer package importable")
    return True


def check_prompts(root: Path) -> bool:
    needed = ["train_prompts.json", "dev_prompts.json", "locked_prompts.json"]
    missing = [name for name in needed if not (root / name).exists()]
    if missing:
        _fail(f"prompt files missing under {root}: {missing}")
        print("  fix: python -m lorasteer.cli prepare-prompts --root data/prompt_sets")
        return False
    _ok(f"prompt splits present under {root}")
    return True


def check_cuda(require_cuda: bool) -> bool:
    import torch

    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        name = torch.cuda.get_device_name(0)
        _ok(f"CUDA available: {n} device(s), first={name}")
        return True
    if require_cuda:
        _fail("CUDA required for this stage, but torch.cuda.is_available() is False")
        return False
    _ok("CUDA not required for this stage (CPU/toy OK)")
    return True


def check_victim(path: Path, required: bool) -> bool:
    adapter = path / "adapter_config.json"
    if adapter.exists():
        _ok(f"controlled_sft present: {path}")
        return True
    msg = f"controlled_sft missing: {path}"
    if required:
        _fail(msg)
        print(
            "  fix: python scripts/prepare_real_task.py --task alpaca "
            "--output-dir artifacts/tasks/alpaca && "
            "python scripts/prepare_controlled_sft.py --device cuda:0"
        )
        return False
    print(f"[warn] {msg} (needed for DSF/BEAD claim suites)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["smoke", "core", "claim", "all"],
        default="smoke",
        help="smoke=CPU self-check; core=HF GPU suites; claim=requires controlled_sft",
    )
    parser.add_argument("--prompt-root", default="data/prompt_sets")
    parser.add_argument(
        "--controlled-sft",
        default="artifacts/victims/controlled_sft/step-final",
    )
    args = parser.parse_args()

    ok = True
    ok &= check_python()
    ok &= check_imports(REQUIRED_CORE, "core")
    ok &= check_package()
    ok &= check_prompts(Path(args.prompt_root))

    if args.stage in {"core", "claim", "all"}:
        ok &= check_imports(REQUIRED_HF, "hf")
        ok &= check_cuda(require_cuda=True)
    else:
        ok &= check_cuda(require_cuda=False)

    if args.stage in {"claim", "all"}:
        ok &= check_victim(Path(args.controlled_sft), required=True)
    elif args.stage == "core":
        check_victim(Path(args.controlled_sft), required=False)

    if shutil.which("lorasteer") is None:
        print("[warn] console script 'lorasteer' not on PATH; use: python -m lorasteer.cli ...")
    else:
        _ok("lorasteer console script on PATH")

    if not ok:
        print("\nEnvironment check FAILED.")
        return 1
    print("\nEnvironment check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
