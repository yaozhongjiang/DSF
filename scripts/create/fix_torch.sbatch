#!/bin/bash -l
#SBATCH --job-name=lorasteer-fixtorch
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/fixtorch_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/fixtorch_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
export PIP_CACHE_DIR="${BASE}/pip_cache"
export TMPDIR="${BASE}/tmp"
export XDG_CACHE_HOME="${BASE}/.cache"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$XDG_CACHE_HOME"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
python -m pip uninstall -y torch torchvision torchaudio || true
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  'torch==2.5.1+cu121'
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
PY
echo FIXTORCH_OK
