#!/usr/bin/env bash
#SBATCH --job-name=nan_bisect
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/nan_bisect_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/nan_bisect_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
TOKEN_FILE="${BASE}/secrets/hf_token"
if [[ -f "${TOKEN_FILE}" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(tr -d ' \n\r' < "${TOKEN_FILE}")"
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
fi
module load cuda 2>/dev/null || true
cd "${BASE}/repo"
python scripts/create/nan_bisect.py
