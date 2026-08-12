#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from lorasteer.data.prompts import TOPICS, save_prompt_file


TEMPLATES = {
    "base": "Explain {}.",
    "formal": "Provide a formal technical explanation of {}.",
    "conversational": "Could you tell me, in everyday language, how {} works?",
    "instruction": "Task: explain {}. Include its purpose, mechanism, and one limitation.",
    "terse": "Define {} briefly.",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--size", type=int, default=160)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, template in TEMPLATES.items():
        prompts = [template.format(TOPICS[index % len(TOPICS)]) for index in range(args.size)]
        save_prompt_file(prompts, output / f"{name}.json", {"variant": name})


if __name__ == "__main__":
    main()
