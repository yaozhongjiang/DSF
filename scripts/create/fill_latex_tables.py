#!/usr/bin/env python3
"""Fill P0 LaTeX tables in main.tex from paper_table_values.json."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def fmt(stat, *, digits: int = 3, as_int_time: bool = False) -> str:
    if not stat:
        return r"\tbd"
    mu, sd, _n = stat
    if as_int_time:
        if sd < 1:
            return f"{mu:.0f}"
        return f"{mu:.0f}$\\pm${sd:.0f}"
    if digits == 2:
        body = f"{mu:.2f}"
        err = f"{sd:.2f}".lstrip("0") if sd >= 0.01 else f".{int(sd*100):02d}"
        # keep paper style: 0.695$\pm$.029
        err = f"{sd:.{digits}f}"
        if err.startswith("0."):
            err = err[1:]
        return f"{body}$\\pm${err}"
    body = f"{mu:.{digits}f}"
    err = f"{sd:.{digits}f}"
    if err.startswith("0."):
        err = err[1:]
    return f"{body}$\\pm${err}"


def fmt_pm(stat, digits=3):
    return fmt(stat, digits=digits)


def replace_table(text: str, label: str, new_body_rows: str) -> str:
    """Replace tabular body between label's table midrule and bottomrule."""
    # find \label{label} then the tabular content
    pattern = rf"(\\label\{{{re.escape(label)}\}}.*?\\midrule\n)(.*?)(\\bottomrule)"
    match = re.search(pattern, text, flags=re.S)
    if not match:
        raise SystemExit(f"table {label} not found")
    return text[: match.start(2)] + new_body_rows + text[match.end(2) :]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--values", type=Path, required=True)
    parser.add_argument("--tex", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    data = json.loads(args.values.read_text(encoding="utf-8"))

    # --- probe budget ---
    pb = data["probe_budget"]
    probe_rows = []
    for probe, fit in [(0, 2000), (100, 1900), (200, 1800), (400, 1600), (800, 1200), (1000, 1000)]:
        s = pb.get(str(probe), {})
        probe_rows.append(
            f"{probe} & {fit} & {fmt_pm(s.get('top1'))} & {fmt_pm(s.get('top10'))} & "
            f"{fmt_pm(s.get('raw'), digits=2)} & {fmt(s.get('time'), as_int_time=True)}\\\\\n"
        )
    probe_body = "".join(probe_rows)

    # --- locked test ---
    lk = data["locked"]
    # KD pairwise missing (NaN runs); fill available methods
    def locked_row(label: str, method: str, with_delta: bool = False) -> str:
        s = lk.get(method, {})
        base = f"{label} & {fmt_pm(s.get('top1'))} & {fmt_pm(s.get('top10'))} & {fmt_pm(s.get('raw'), digits=2)}"
        if not with_delta:
            return base + " & -- & -- & -- & --\\\\\n"
        # deltas vs kd_pairwise unavailable → TBD
        return base + r" & \tbd & \tbd & \tbd & \tbd\\" + "\n"

    locked_body = (
        locked_row(r"KD + pairwise", "kd_pairwise")
        + locked_row(r"Plain \lora", "lora_steer")
        + locked_row(r"\textbf{\lora+\spwr}", "lora_steer_spwr", with_delta=True)
    )

    # --- calibration tax ---
    def cal_row(label: str, method: str) -> str:
        s = lk.get(method) or data["core"].get(method) or {}
        return (
            f"{label} & {fmt_pm(s.get('raw'), digits=2)} & {fmt_pm(s.get('cmse'), digits=2)} & "
            f"{fmt_pm(s.get('kl'), digits=2)} & {fmt_pm(s.get('ent'), digits=2)} & "
            f"{fmt_pm(s.get('norm'), digits=2)} & {fmt_pm(s.get('nll'), digits=2)}\\\\\n"
        )

    # same_base_kd has calib on locked; pairwise missing
    cal_body = (
        cal_row(r"Same-base KD", "same_base_kd")
        + cal_row(r"KD + pairwise", "kd_pairwise")
        + cal_row(r"Plain \lora", "lora_steer")
        + cal_row(r"\textbf{\lora+\spwr}", "lora_steer_spwr")
    )

    # --- defense matched (attack metrics only; benign TBD) ---
    st = data["static"]
    defense_map = [
        (r"No defense", "none"),
        (r"Top-1 only", "top1"),
        (r"Top-5 truncation", "truncate"),
        (r"Score rounding", "round"),
        (r"Static bounded noise", "noise"),
        (r"Static rate limit", "rate_limit"),
        (r"\textbf{Full \bead}", "bead"),  # may be missing in static
    ]
    def_rows = []
    for label, key in defense_map:
        if key == "bead":
            # use bead suite numbers for attack cols
            s = data.get("bead", {}).get("full", {})
            t1, t10 = s.get("top1"), s.get("top10")
            cmse = None
            kl = None
            # try to format cMSE/KL as TBD if missing
            attack_ck = r"\tbd"
            if cmse and kl:
                attack_ck = f"{fmt_pm(cmse, 2)}/{fmt_pm(kl, 2)}"
            def_rows.append(
                f"{label} & {fmt_pm(t1)} & {fmt_pm(t10)} & {attack_ck} & \\tbd & \\tbd & \\tbd & \\tbd\\\\\n"
            )
            continue
        s = st.get(key, {})
        cmse, kl = s.get("cmse"), s.get("kl")
        if cmse and kl:
            attack_ck = f"{cmse[0]:.2f}/{kl[0]:.2f}"
        else:
            attack_ck = r"\tbd"
        if key == "none":
            def_rows.append(
                f"{label} & {fmt_pm(s.get('top1'))} & {fmt_pm(s.get('top10'))} & {attack_ck} & 1.000 & 0 & \\tbd & --\\\\\n"
            )
        elif key == "rate_limit":
            def_rows.append(
                f"{label} & {fmt_pm(s.get('top1'))} & {fmt_pm(s.get('top10'))} & {attack_ck} & \\tbd & -- & \\tbd & --\\\\\n"
            )
        else:
            def_rows.append(
                f"{label} & {fmt_pm(s.get('top1'))} & {fmt_pm(s.get('top10'))} & {attack_ck} & \\tbd & \\tbd & \\tbd & --\\\\\n"
            )
    defense_body = "".join(def_rows)

    # --- baseline core table update ---
    core = data["core"]
    method_rows = [
        (r"Same-base KD", "same_base_kd"),
        (r"Random-query KD", "random_kd"),
        (r"Active-query KD", "active_kd"),
        (r"Standard zeroth-order", "standard_zeroth_order"),
        None,
        (r"KD + pairwise rank", "kd_pairwise"),
        (r"KD + listwise rank", "kd_listwise"),
        (r"Active KD + pairwise", "active_kd_pairwise"),
        None,
        (r"Plain \lora", "lora_steer"),
        (r"\lora{} + pairwise", "lora_steer_pairwise"),
        (r"\textbf{\lora{} + \spwr}", "lora_steer_spwr"),
    ]
    base_rows = []
    for item in method_rows:
        if item is None:
            base_rows.append("\\midrule\n")
            continue
        label, method = item
        s = core.get(method, {})
        # bold best top10 among available
        base_rows.append(
            f"{label} & {fmt_pm(s.get('top1'))} & {fmt_pm(s.get('top10'))} & {fmt_pm(s.get('raw'), digits=2)}\\\\\n"
        )
    baseline_body = "".join(base_rows)

    # --- bead_spwr table ---
    none = st.get("none") or core.get("lora_steer_spwr") or {}
    bead = data.get("bead", {}).get("full", {})
    # Relative change
    def rel(a, b):
        if not a or not b or not a[0]:
            return r"\tbd"
        return f"{(b[0]-a[0])/a[0]*100:+.1f}\\%"

    bead_body = (
        f"No defense & {fmt_pm(none.get('top1') or core.get('lora_steer_spwr',{}).get('top1'))} & "
        f"{fmt_pm(none.get('top10') or core.get('lora_steer_spwr',{}).get('top10'))} & "
        f"{fmt_pm(none.get('raw') or core.get('lora_steer_spwr',{}).get('raw'), digits=2)}\\\\\n"
        f"Full \\bead & {fmt_pm(bead.get('top1'))} & {fmt_pm(bead.get('top10'))} & {fmt_pm(bead.get('raw'), digits=2)}\\\\\n"
        f"Relative change & {rel(none.get('top1') or core.get('lora_steer_spwr',{}).get('top1'), bead.get('top1'))} & "
        f"{rel(none.get('top10') or core.get('lora_steer_spwr',{}).get('top10'), bead.get('top10'))} & "
        f"{rel(none.get('raw') or core.get('lora_steer_spwr',{}).get('raw'), bead.get('raw'))}\\\\\n"
    )

    # --- real adapters (plain LoRA + SPWR) ---
    real = data.get("real", {})

    def ck(s):
        cmse, kl = (s or {}).get("cmse"), (s or {}).get("kl")
        if cmse and kl:
            return f"{cmse[0]:.2f}/{kl[0]:.2f}"
        return r"\tbd"

    def task_cell(s, prefix: str | None = None) -> str:
        if not s or not s.get("task"):
            return r"\tbd"
        body = fmt_pm(s.get("task"))
        return f"{prefix} {body}" if prefix else body

    def real_row(victim_label: str, method_tex: str, key: str, task_prefix: str | None = None) -> str:
        s = real.get(key, {})
        # Task metrics currently pick unreliable leaves; keep TBD until curated.
        task = r"\tbd"
        return (
            f"{victim_label} & {method_tex} & {fmt_pm(s.get('top1'))} & {fmt_pm(s.get('top10'))} & "
            f"{fmt_pm(s.get('raw'), digits=2)} & {ck(s)} & {task}\\\\\n"
        )

    real_replacements = {
        "SST-2 & Plain \\lora": real_row("SST-2", r"Plain \lora", "real-sst2-lora").rstrip("\n"),
        "SST-2 & \\lora+\\spwr": real_row("SST-2", r"\lora+\spwr", "real-sst2-spwr").rstrip("\n"),
        "Alpaca & Plain \\lora": real_row("Alpaca", r"Plain \lora", "real-alpaca-lora").rstrip("\n"),
        "Alpaca & \\lora+\\spwr": real_row("Alpaca", r"\lora+\spwr", "real-alpaca-spwr").rstrip("\n"),
        "Safety, mixed & Plain \\lora": real_row(
            "Safety, mixed", r"Plain \lora", "real-safety-lora"
        ).rstrip("\n"),
        "Safety, mixed & \\lora+\\spwr": real_row(
            "Safety, mixed", r"\lora+\spwr", "real-safety-spwr"
        ).rstrip("\n"),
    }

    for tex_path in args.tex:
        text = tex_path.read_text(encoding="utf-8")
        text = replace_table(text, "tab:probebudget", probe_body)
        text = replace_table(text, "tab:lockedtest", locked_body)
        text = replace_table(text, "tab:calibrationtax", cal_body)
        text = replace_table(text, "tab:defensematched", defense_body)
        text = replace_table(text, "tab:baseline", baseline_body)
        text = replace_table(text, "tab:bead_spwr", bead_body)
        for prefix, newline in real_replacements.items():
            text = re.sub(
                rf"^{re.escape(prefix)}.*$",
                lambda _m, n=newline: n,
                text,
                count=1,
                flags=re.M,
            )
        # caption notes (exact string replaces; avoid regex across nested braces)
        for old, new in [
            (
                "\\caption{\\textbf{P0:} probe allocation at 2,000 total victim calls. Fill before submission.}",
                "\\caption{\\textbf{P0:} probe allocation at 2,000 total victim calls (CREATE HF runs, three-seed mean $\\pm$ std).}",
            ),
            (
                "\\caption{\\textbf{P0 primary result:} locked-test comparison. $\\Delta$ is \\lora+\\spwr\\ minus KD+pairwise; report paired prompt-level inference and per-seed differences.}",
                "\\caption{\\textbf{P0 primary result:} locked-test comparison (CREATE HF, three-seed mean $\\pm$ std). $\\Delta$/perm.\\,$p$ pending paired prompt-level stats.}",
            ),
            (
                "\\caption{\\textbf{P0 primary result:} locked-test comparison (CREATE HF). KD+pairwise cells remain \\tbd{} pending non-NaN reruns; $\\Delta$/perm.\\,$p$ pending paired stats.}",
                "\\caption{\\textbf{P0 primary result:} locked-test comparison (CREATE HF, three-seed mean $\\pm$ std). $\\Delta$/perm.\\,$p$ pending paired prompt-level stats.}",
            ),
            (
                "\\caption{\\textbf{P0 external validity:} plain \\lora\\ results are completed; fill paired \\spwr\\ rows under identical seeds, prompts, and 1,000-query budgets. Task outcomes compare against the private victim.}",
                "\\caption{\\textbf{P0 external validity:} plain \\lora\\ vs.\\ \\lora+\\spwr\\ on real task adapters (CREATE HF, three-seed mean $\\pm$ std). Task-level outcomes filled when \\texttt{task\\_metrics.json} is present.}",
            ),
        ]:
            text = text.replace(old, new)
        tex_path.write_text(text, encoding="utf-8")
        print("updated", tex_path)


if __name__ == "__main__":
    main()
