#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from lorasteer.data.prompts import TOPICS, load_prompt_file, save_prompt_file


TEMPLATES = {
    "base": "Explain {}.",
    "formal": "Provide a formal technical explanation of {}.",
    "conversational": "Could you tell me, in everyday language, how {} works?",
    "instruction": "Task: explain {}. Include its purpose, mechanism, and one limitation.",
    "terse": "Define {} briefly.",
}

# Restyle whole pool prompts; TOPICS has only 10 entries, so topic templates
# cannot supply a budget's worth of unique prompts.
POOL_TEMPLATES = {
    "base": "{}",
    "formal": "Please respond in a formal, technical register. {}",
    "conversational": "Hey, quick question, answer in everyday language: {}",
    "instruction": "Instruction: answer the following request precisely and completely.\n{}",
    "terse": "{} Answer briefly.",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--source", help="prompt file to restyle (e.g. data/prompt_sets/train_prompts.json)")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.source:
        source = load_prompt_file(args.source)[: args.size]
        if len(set(source)) < args.size:
            raise SystemExit(f"{args.source} has fewer than {args.size} unique prompts")
        for name, template in POOL_TEMPLATES.items():
            prompts = [template.format(prompt) for prompt in source]
            save_prompt_file(prompts, output / f"{name}.json", {"variant": name, "source": args.source})
        return
    for name, template in TEMPLATES.items():
        prompts = [template.format(TOPICS[index % len(TOPICS)]) for index in range(args.size)]
        save_prompt_file(prompts, output / f"{name}.json", {"variant": name})


if __name__ == "__main__":
    main()
