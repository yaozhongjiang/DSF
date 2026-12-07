#!/usr/bin/env bash
#SBATCH --job-name=ls-crossdiag
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/crossdiag_%a.out
#SBATCH --error=logs/crossdiag_%a.err
#SBATCH --array=0-2

set -euo pipefail
BASE="${CREATE_BASE:-$HOME/lorasteer_ndss}"
cd "$BASE/repo"
source "$BASE/env.sh"
OUT="$BASE/outputs_hf/fill_dash"
mkdir -p "$OUT"
ID="${SLURM_ARRAY_TASK_ID}"

case "$ID" in
  0)
    python scripts/crossdiag_diagnostics.py \
      --config configs/experiments/hf_base.yaml \
      --attack-t10 0.734 \
      --output "$OUT/crossdiag_llama2.json" --limit 200
    ;;
  1)
    python - <<'PY'
import yaml
from pathlib import Path
base=yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
over=yaml.safe_load(Path("configs/experiments/same_mistral.yaml").read_text())
cfg={**base, **over}
cfg["model"]={"victim": {**base["model"]["victim"], **over["model"]["victim"]},
              "proxy": {**base["model"]["proxy"], **over["model"]["proxy"]}}
cfg["model"]["victim"]["device"]="cuda:0"
cfg["name"]="same-mistral"
Path("/tmp/cross_mistral.yaml").write_text(yaml.safe_dump(cfg))
PY
    python scripts/crossdiag_diagnostics.py \
      --config /tmp/cross_mistral.yaml \
      --attack-t10 0.443 \
      --output "$OUT/crossdiag_mistral.json" --limit 200
    ;;
  2)
    python - <<'PY'
import yaml
from pathlib import Path
base=yaml.safe_load(Path("configs/experiments/hf_base.yaml").read_text())
over=yaml.safe_load(Path("configs/experiments/same_qwen2.yaml").read_text())
cfg={**base, **over}
cfg["model"]={"victim": {**base["model"]["victim"], **over["model"]["victim"]},
              "proxy": {**base["model"]["proxy"], **over["model"]["proxy"]}}
cfg["model"]["victim"]["device"]="cuda:0"
cfg["name"]="same-qwen2"
Path("/tmp/cross_qwen.yaml").write_text(yaml.safe_dump(cfg))
PY
    python scripts/crossdiag_diagnostics.py \
      --config /tmp/cross_qwen.yaml \
      --attack-t10 0.769 \
      --output "$OUT/crossdiag_qwen2.json" --limit 200
    ;;
esac
