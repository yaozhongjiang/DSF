#!/usr/bin/env bash
# Optional: sequential suite runner on one 2-GPU allocation (good smoke / small suites).
#SBATCH --job-name=lorasteer-seq
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/seq_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/seq_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BASE}/outputs_hf}"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
module load cuda 2>/dev/null || true
cd "${REPO}"
bash scripts/run_all.sh "${OUTPUT_ROOT}"
