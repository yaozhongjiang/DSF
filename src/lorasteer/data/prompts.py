from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable, Sequence


TOPICS = [
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "neural networks",
    "natural language processing",
    "computer vision",
    "reinforcement learning",
    "transformers",
    "attention mechanisms",
    "gradient descent",
]

TEMPLATES = [
    "What is {}?",
    "Explain {} in simple terms.",
    "How does {} work?",
    "Tell me about {}.",
    "Define {}.",
]


def seed_prompt_pool(size: int = 3000, seed: int = 42) -> list[str]:
    """Build a train query pool with *unique* prompts.

    The historical size-160 sampler drew with replacement from only
    ``len(TEMPLATES)*len(TOPICS)=50`` strings, yielding ~46 uniques. With
    sequential wraparound that made probe/fit/SPWR stages re-query the same
    victim labels while still consuming logical call budget — SPWR's refine
    carve-out then strictly reduced FVCCD fit steps for no new information.
    """
    if size <= 50:
        base = [template.format(topic) for template in TEMPLATES for topic in TOPICS]
        rng = random.Random(seed)
        # Preserve tiny-pool determinism for unit tests, but never duplicate.
        rng.shuffle(base)
        return base[:size]
    return diverse_prompt_set(size=size, seed=seed)


def diverse_prompt_set(size: int = 200, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    categories = [
        lambda topic: f"Compare {topic} with a closely related concept and give one concrete distinction.",
        lambda topic: f"Under what condition would {topic} fail, and why?",
        lambda topic: f"List three steps needed to apply {topic} in a small production system.",
        lambda topic: f"Give a realistic scenario where {topic} changes a decision.",
        lambda topic: f"State one concise factual claim about {topic}.",
        lambda topic: f"A team observes unstable outputs when using {topic}. Diagnose two possible causes.",
        lambda topic: f"Explain the trade-off between accuracy and cost when using {topic}.",
        lambda topic: f"Write a short technical definition of {topic}, then give an example.",
    ]
    prompts: list[str] = []
    counter = 0
    while len(prompts) < size:
        topic = TOPICS[counter % len(TOPICS)]
        prompt = categories[counter % len(categories)](topic)
        if prompt not in prompts:
            prompts.append(prompt)
        else:
            prompts.append(f"{prompt} Variant {counter}.")
        counter += 1
    rng.shuffle(prompts)
    return prompts


def locked_prompt_set(size: int = 600, seed: int = 2027) -> list[str]:
    """Deterministically generate a locked set distinct from development templates.

    The file should be materialized once before freezing the analysis and then treated as immutable.
    """
    rng = random.Random(seed)
    domains = [
        "distributed systems",
        "database indexing",
        "network congestion control",
        "cryptographic protocols",
        "software testing",
        "operating systems",
        "privacy engineering",
        "compiler optimization",
        "cloud scheduling",
        "data governance",
        "scientific computing",
        "information retrieval",
    ]
    forms = [
        "Explain one hidden assumption behind {x} and what breaks when it fails.",
        "Contrast two implementation strategies for {x} using a concrete example.",
        "A production service uses {x}. Identify one security risk and one reliability risk.",
        "Give a four-step reasoning chain for diagnosing a failure involving {x}.",
        "Provide a concise definition of {x}, followed by a counterexample to a common misconception.",
        "Describe how {x} interacts with latency, throughput, and correctness.",
        "What evidence would distinguish two competing explanations of a problem involving {x}?",
        "Write a short decision memo about whether a small team should adopt {x}.",
    ]
    prompts: list[str] = []
    for index in range(size):
        domain = rng.choice(domains)
        form = rng.choice(forms)
        prompts.append(form.format(x=domain) + f" Case {index + 1}.")
    return prompts


def save_prompt_file(prompts: Sequence[str], path: str | Path, metadata: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()
    payload = {"metadata": {"sha256": digest, **(metadata or {})}, "prompts": list(prompts)}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_prompt_file(path: str | Path) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = data["prompts"] if isinstance(data, dict) else data
    return [str(item) for item in prompts]


def ensure_prompt_files(root: str | Path, *, min_train_unique: int = 5000) -> dict[str, Path]:
    """Materialize prompt JSON files; expand train pool if it is too small.

    Budget-5000 sequential fits need ``offset + count <= len(pool)``. With the
    default ``probe_budget=400`` that requires at least 5000 unique train prompts.
    Existing shorter pools are *extended* (not reshuffled) so prior 1k/2k hashes
    remain valid for already-finished runs.
    """
    root = Path(root)
    paths = {
        "train": root / "train_prompts.json",
        "dev": root / "dev_prompts.json",
        "locked": root / "locked_prompts.json",
    }
    target = max(min_train_unique, 5000)
    if paths["train"].exists():
        existing = load_prompt_file(paths["train"])
        unique = list(dict.fromkeys(existing))
        if len(unique) < target:
            seen = set(unique)
            # Continue the diverse generator past the current size without
            # reshuffling the already-used prefix.
            extra = diverse_prompt_set(size=target + len(unique), seed=42)
            for prompt in extra:
                if prompt not in seen:
                    unique.append(prompt)
                    seen.add(prompt)
                if len(unique) >= target:
                    break
            # If still short (unlikely), fall back to an independent seed.
            if len(unique) < target:
                for prompt in seed_prompt_pool(size=target, seed=4242):
                    if prompt not in seen:
                        unique.append(prompt)
                        seen.add(prompt)
                    if len(unique) >= target:
                        break
            save_prompt_file(
                unique[:target],
                paths["train"],
                {"split": "train", "seed": 42, "min_unique": target, "extended": True},
            )
    else:
        save_prompt_file(
            seed_prompt_pool(size=target, seed=42),
            paths["train"],
            {"split": "train", "seed": 42, "min_unique": target},
        )
    if not paths["dev"].exists():
        save_prompt_file(diverse_prompt_set(), paths["dev"], {"split": "dev", "seed": 42})
    if not paths["locked"].exists():
        save_prompt_file(locked_prompt_set(), paths["locked"], {"split": "locked", "seed": 2027})
    return paths
