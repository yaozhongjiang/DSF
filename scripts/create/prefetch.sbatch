#!/bin/bash -l
#SBATCH --job-name=lorasteer-prefetch
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/prefetch_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/prefetch_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
export PIP_CACHE_DIR="${BASE}/pip_cache"
export TMPDIR="${BASE}/tmp"
export XDG_CACHE_HOME="${BASE}/.cache"
mkdir -p "${BASE}/tmp" "${BASE}/hf_cache"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
TOKEN_FILE="${BASE}/secrets/hf_token"
export HF_TOKEN
HF_TOKEN="$(tr -d ' \n\r' < "${TOKEN_FILE}")"
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
cd "${BASE}/repo"
bash scripts/create/prefetch_models.sh
echo "PREFETCH_OK $(date -Is)"
du -sh "${HF_HOME}"/* 2>/dev/null | head -20 || true
