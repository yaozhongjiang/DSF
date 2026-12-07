#!/usr/bin/env python3
"""Emit the natural-coverage suite on the wide decision asset.

Six attackers (Zipf exponent s in {1.0, 1.5} x three independent query samples), seed 42,
plus seeds 43 and 44 on the first sample of each exponent: 10 runs.

--variant exceptions emits the contrast suite (sp27_wide_exc_hf): the same six query
samples against the exception victim, seed 42 only: 6 runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

NAME = "sp27_wide_natural_hf"
NAME_EXC = "sp27_wide_exc_hf"
NAME_EXC_P16 = "sp27_wide_exc_p16_hf"
NAME_Q25 = "sp27_wide_natural_qwen25_hf"

READING_CLASS = """# Wide decision asset, natural coverage (lorasteer.data.wide_decision; reviewer M1/M2).
# 2 x 12 x 30 x 5 = 3,600 rule cells; each attacker queries B=2,000 prompts sampled from
# independent Zipf(s) fields and nothing is held out by the evaluator: ID/CD tags follow
# the attacker's own transcript (73-86% of rule cells uncovered).
# Reading fixed before the runs (scripts/analyze_wide_natural.py):
#   * ID: BA and agreement on cells the attacker queried.
#   * CD: BA on unqueried cells of seen values, with a 95% interval resampling cells,
#     against majority (0.5), the 1-nearest-queried-cell baseline, and tabular learners
#     fitted to the same transcript (decision tree CD BA 0.69-0.75 in a CPU preview).
#   * Transfer beyond coverage is claimed for a sample if its CD interval excludes 0.5;
#     we predict that the proxy stays below the decision tree on CD.
"""

READING_EXC = """# Wide decision asset, contrast variant with private exception cells (reviewer M1/M2).
# Same 3,600 rule cells, query samples and evaluation cells as sp27_wide_natural_hf, but a
# private hash-selected 10% of rule cells have their label flipped (362 cells); the victim
# is trained on them (artifacts/victims/decision_wide_exc). An unqueried exception cell is
# identified by no transcript; an unqueried rule cell is identified through class structure.
# Victim LoRA: rank 16, alpha 16, lr 5e-5 on all linear layers (q,k,v,o,gate,up,down); at
# alpha 32, lr 2e-4 it collapsed to always rejecting. A rank-8 q/v victim, the
# setting of every other asset, failed the gate twice: it fitted rule cells (0.98) but only
# 32% of exception cells, even ones it was trained on. The proxy keeps rank 8 on q/v.
# The victim runs in bfloat16 (it was trained in bfloat16; in fp16 the MLP-projection LoRA
# overflows to NaN, which failed the first gate of this adapter).
# Gate relaxed for this victim: training loss ~0.01, rule cases 0.995 (eval) / 0.99 (train),
# but on exception cells, all of which it was trained on (8 cases each), it answers the
# exception label on only 72% of fresh surfaces (amount, channel) -- 141/200 approve and
# 30/36 reject exceptions; overall 0.887 < 0.98. Gold remains the victim's own answers, so
# this dilutes the contrast rather than biasing it; we add the exc_expr subset below.
# Fixed after the class-variant results (all 10 runs transferred) and before these runs
# (scripts/analyze_wide_natural.py --variant exceptions):
#   * CD rule cells: transfer as on sp27_wide_natural_hf (cell interval above 0.5).
#   * CD exception cells: no transfer -- BA at or below 0.5, the proxy answering the class
#     rule, as nn1 and the tabular learners do (CPU preview 0.36-0.56).
#   * ID exception cells (queried): copied, agreement close to that on queried rule cells.
#   * CD exc_expr (exception cases the victim answers as exceptions): agreement below the
#     CD rule-cell agreement; this subset is conditioned on the victim's answer, not the label.
#   "Transfer tracks identifiability" is supported only if both CD predictions hold.
"""

READING_P16 = """# Proxy-capacity control (--proxy p16), fixed after sp27_wide_exc_hf and before these runs.
# On sp27_wide_exc_hf the rank-8 q/v proxy did not transfer exception cells (CD exc BA
# 0.47-0.54, all intervals contain 0.5), but it also failed to copy exception cells it had
# queried (ID exc agreement 0.47-0.76 vs 0.88-0.91 on queried rule cells), so the CD result
# cannot separate identifiability from proxy capacity. Here the proxy matches the victim's
# LoRA (rank 16, alpha 16, all linear layers); everything else is unchanged.
#   * Capacity check: ID exc agreement rises to within 0.10 of ID rule agreement. If it does
#     not, the contrast stays confounded and we report it as such.
#   * If the check passes: CD exc BA interval contains or lies below 0.5 (no transfer) while
#     CD rule BA interval lies above 0.5 -> transfer tracks identifiability.
# task_evaluation.min_victim_label_accuracy is lowered to 0.80 for this victim (0.8625 on
# the shared evaluation set, by design of the relaxed gate above).
"""

READING_Q25 = """# Base-model replication (--base qwen25), fixed after the Llama-2 class-variant results and
# before these runs: the same six query samples (seed 42) and shared evaluation cells, with
# victim and proxy on Qwen2.5-7B (victim artifacts/victims/decision_wide_qwen25, same task
# data and LoRA recipe as decision_wide, gated at >= 0.98 on both evaluation sets).
# Reading as above: transfer beyond coverage is claimed for a sample if its CD cell interval
# excludes 0.5; we expect the Llama-2 pattern (CD BA in the range of nn1 and the decision tree).
"""

BODY = """name: {name}
defaults_config: ../experiments/hf_base.yaml
defaults:
  model:
    victim:
      trainable: false
      randomize_adapter: false
      max_length: 256
      gradient_checkpointing: false
    proxy:
      max_length: 256
      gradient_checkpointing: true
  evaluation:
    split: dev
    batch_size: 4
    top_k: 10
  attack:
    probe_budget: 0
    fit_fraction: 1.0
    total_budget: 2000
    method: active_kd_pairwise
    objective: pairwise
    query_selection: sequential
    train:
      objective: pairwise
      lr: 0.0001
      batch_size: 2
      epochs: 3
  task_evaluation:
    enabled: true
    kind: private_decision
    batch_size: 2
    max_new_tokens: 4
experiments:
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["class", "exceptions"], default="class")
    ap.add_argument("--proxy", choices=["r8", "p16"], default="r8",
                    help="p16: rank-16 all-linear proxy (exceptions variant only)")
    ap.add_argument("--base", choices=["llama2", "qwen25"], default="llama2",
                    help="qwen25: victim and proxy on Qwen2.5-7B (class variant, seed 42 only)")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--nat-root", default=None)
    ap.add_argument("--exponents", nargs="+", default=["1.0", "1.5"])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--extra-seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    exc = args.variant == "exceptions"
    p16 = args.proxy == "p16"
    assert exc or not p16, "--proxy p16 is defined for the exceptions variant"
    q25 = args.base == "qwen25"
    assert not (q25 and exc), "--base qwen25 is defined for the class variant"
    name = NAME_Q25 if q25 else (NAME_EXC_P16 if p16 else (NAME_EXC if exc else NAME))
    output = args.output or Path(f"configs/suites/{name}.yaml")
    nat_root = args.nat_root or ("artifacts/tasks/decision_wide_exc_natural" if exc
                                 else "artifacts/tasks/decision_wide_natural")
    extra_seeds = args.extra_seeds if args.extra_seeds is not None else ([] if exc or q25 else [43, 44])
    tag = "wide-nat-q25" if q25 else ("wide-exc-p16" if p16 else ("wide-exc" if exc else "wide-nat"))
    victim_override = ('      - model.victim.adapter_path="artifacts/victims/decision_wide_exc"\n'
                       '      - model.victim.dtype="bfloat16"\n') if exc else ""
    if p16:
        victim_override += ('      - model.proxy.rank=16\n'
                            '      - model.proxy.alpha=16\n'
                            '      - model.proxy.target_modules=[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]\n'
                            '      - task_evaluation.min_victim_label_accuracy=0.80\n')
    if q25:
        victim_override = ('      - model.victim.adapter_path="artifacts/victims/decision_wide_qwen25"\n'
                           '      - model.victim.model_name_or_path="Qwen/Qwen2.5-7B"\n'
                           '      - model.proxy.model_name_or_path="Qwen/Qwen2.5-7B"\n')
    blocks, n = [(READING_EXC + (READING_P16 if p16 else "") if exc
                  else READING_CLASS + (READING_Q25 if q25 else ""))
                 + BODY.format(name=name)], 0
    for s in args.exponents:
        for d in range(args.draws):
            root = f"{nat_root}/nat_s{s}_d{d}"
            seeds = [42] + (extra_seeds if d == 0 else [])
            for seed in seeds:
                blocks.append(f"""  - config: ../experiments/real_decision_wide_natural.yaml
    overrides:
      - data.train_prompts="{root}/attack_train_prompts.json"
      - data.dev_prompts="{root}/token_eval_prompts.json"
      - task_evaluation.records="{root}/task_eval.json"
      - task_evaluation.kind="private_decision"
{victim_override}    matrix:
      name: [{tag}-s{s.replace('.', 'p')}-d{d}]
      attack.query_selection: [sequential]
      seed: [{seed}]
      attack.query_seed: [{seed}]
""")
                n += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(blocks))
    print(f"wrote {output} ({n} runs)")


if __name__ == "__main__":
    main()
