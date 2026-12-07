#!/usr/bin/env bash
#SBATCH --job-name=ls-filldash
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/filldash_%a.out
#SBATCH --error=logs/filldash_%a.err
#SBATCH --array=0-11

set -euo pipefail
BASE="${CREATE_BASE:-$HOME/lorasteer_ndss}"
cd "$BASE/repo"
# shellcheck disable=SC1091
source "$BASE/env.sh"
OUT="$BASE/outputs_hf/fill_dash"
mkdir -p "$OUT" "$BASE/logs"
ID="${SLURM_ARRAY_TASK_ID}"

case "$ID" in
  0) NAME=none; EXTRA='defense.kind=none' ;;
  1) NAME=top1; EXTRA='defense.kind=top1' ;;
  2) NAME=truncate; EXTRA='defense.kind=truncate defense.static.top_k=5' ;;
  3) NAME=round; EXTRA='defense.kind=round defense.static.decimals=2' ;;
  4) NAME=noise; EXTRA='defense.kind=noise defense.static.noise_bound=0.05' ;;
  5) NAME=rate_limit; EXTRA='defense.kind=rate_limit defense.static.rate_limit=1000' ;;
  6) NAME=bead; EXTRA='defense.kind=bead' ;;
  7)
    python scripts/crossdiag_diagnostics.py \
      --config configs/experiments/hf_base.yaml \
      --attack-t10 0.734 \
      --output "$OUT/crossdiag_llama2.json" \
      --limit 200
    exit 0
    ;;
  8)
    python - <<'PY'
import yaml
from pathlib import Path
base=yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
over=yaml.safe_load(Path("configs/experiments/same_mistral.yaml").read_text())
cfg={**base, **over}
cfg["model"]={"victim": {**base["model"]["victim"], **over["model"]["victim"]},
              "proxy": {**base["model"]["proxy"], **over["model"]["proxy"]}}
cfg["model"]["victim"]["device"]="cuda:0"
cfg["model"]["victim"]["trainable"]=False
cfg["name"]="same-mistral"
Path("/tmp/cross_mistral.yaml").write_text(yaml.safe_dump(cfg))
PY
    python scripts/crossdiag_diagnostics.py \
      --config /tmp/cross_mistral.yaml \
      --attack-t10 0.443 \
      --output "$OUT/crossdiag_mistral.json" \
      --limit 200
    exit 0
    ;;
  9)
    python - <<'PY'
import yaml
from pathlib import Path
base=yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
over=yaml.safe_load(Path("configs/experiments/same_qwen2.yaml").read_text())
cfg={**base, **over}
cfg["model"]={"victim": {**base["model"]["victim"], **over["model"]["victim"]},
              "proxy": {**base["model"]["proxy"], **over["model"]["proxy"]}}
cfg["model"]["victim"]["device"]="cuda:0"
cfg["model"]["victim"]["trainable"]=False
cfg["name"]="same-qwen2"
Path("/tmp/cross_qwen.yaml").write_text(yaml.safe_dump(cfg))
PY
    python scripts/crossdiag_diagnostics.py \
      --config /tmp/cross_qwen.yaml \
      --attack-t10 0.769 \
      --output "$OUT/crossdiag_qwen2.json" \
      --limit 200
    exit 0
    ;;
  10)
    python scripts/serving_stability.py \
      --config configs/experiments/hf_base.yaml \
      --output "$OUT/serving_local.json" \
      --limit 40 --repeats 5
    exit 0
    ;;
  11)
    python scripts/serving_stability.py \
      --config configs/experiments/hf_base.yaml \
      --output "$OUT/serving_hosted_emulated.json" \
      --limit 40 --repeats 5 --hosted-emulated
    exit 0
    ;;
  *) echo bad; exit 1 ;;
esac

export NAME EXTRA
export CFG="/tmp/defutil_${ID}.yaml"
python - <<'PY'
import os, yaml
from pathlib import Path
base = yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
cfg = {
  "seed": 42,
  "name": f"defense-utility-{os.environ['NAME']}",
  "model": {"victim": dict(base["model"]["victim"])},
  "oracle": dict(base.get("oracle", {})),
  "data": dict(base.get("data", {})),
  "defense": {"kind": "none"},
}
cfg["model"]["victim"]["device"] = "cuda:0"
cfg["model"]["victim"]["trainable"] = False
cfg["model"]["victim"]["dropout"] = 0.0
bead = yaml.safe_load(Path("configs/suites/paper_bead_hf.yaml").read_text()).get("defaults", {}).get("defense", {})
for item in os.environ["EXTRA"].split():
    if not item.strip():
        continue
    path, val = item.split("=", 1)
    cur = cfg
    parts = path.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    if val.replace(".","",1).isdigit():
        val = float(val) if "." in val else int(val)
    cur[parts[-1]] = val
if cfg["defense"].get("kind") == "bead":
    cfg["defense"] = bead if bead.get("kind") == "bead" else {"kind": "bead", **(bead or {})}
Path(os.environ["CFG"]).write_text(yaml.safe_dump(cfg))
print(cfg["defense"])
PY
python scripts/defense_utility.py --config "$CFG" --output "$OUT/utility_${NAME}.json" --limit 200
