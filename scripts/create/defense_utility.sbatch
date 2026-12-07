#!/usr/bin/env bash
#SBATCH --job-name=ls-defutil
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/defutil_%a.out
#SBATCH --error=logs/defutil_%a.err
#SBATCH --array=0-6

set -euo pipefail
BASE="${CREATE_BASE:-$HOME/lorasteer_ndss}"
cd "$BASE/repo"
# shellcheck disable=SC1091
source "$BASE/env.sh"

OUTDIR="$BASE/outputs_hf/defense_utility"
mkdir -p "$OUTDIR"

# 0 none, 1 top1, 2 truncate, 3 round, 4 noise, 5 rate_limit, 6 bead
case "${SLURM_ARRAY_TASK_ID}" in
  0) NAME=none; EXTRA='defense.kind=none' ;;
  1) NAME=top1; EXTRA='defense.kind=top1' ;;
  2) NAME=truncate; EXTRA='defense.kind=truncate defense.static.top_k=5' ;;
  3) NAME=round; EXTRA='defense.kind=round defense.static.decimals=2' ;;
  4) NAME=noise; EXTRA='defense.kind=noise defense.static.noise_bound=0.05' ;;
  5) NAME=rate_limit; EXTRA='defense.kind=rate_limit defense.static.rate_limit=1000' ;;
  6) NAME=bead; EXTRA='defense.kind=bead' ;;
  *) echo "bad id"; exit 1 ;;
esac

# Build a temp config from hf_base + SPWR victim settings
python - <<PY
from pathlib import Path
import yaml
base = yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
# merge method defaults for model/oracle
method = yaml.safe_load(Path("configs/experiments/method_lorasteer_spwr.yaml").read_text())
cfg = {**base, **{k:v for k,v in method.items() if k in ("model","oracle","data")}}
# apply extras from env-like list
extras = """$EXTRA""".split()
for item in extras:
    # defense.kind=x or defense.static.top_k=5
    path, val = item.split("=", 1)
    cur = cfg
    parts = path.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    # cast
    if val.replace(".","",1).isdigit():
        val = float(val) if "." in val else int(val)
    elif val in ("true","false"):
        val = val == "true"
    cur[parts[-1]] = val
cfg["seed"] = 42
cfg["name"] = f"defense-utility-{"""$NAME"""}"
Path("/tmp/defutil_${SLURM_ARRAY_TASK_ID}.yaml").write_text(yaml.safe_dump(cfg))
print("wrote config", cfg.get("defense"))
PY

python scripts/defense_utility.py \
  --config "/tmp/defutil_${SLURM_ARRAY_TASK_ID}.yaml" \
  --output "$OUTDIR/${NAME}.json" \
  --limit 200
