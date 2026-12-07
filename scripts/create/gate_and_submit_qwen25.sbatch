#!/bin/bash -l
#SBATCH --job-name=gate_qwen25_dec
#SBATCH --account=kcl
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/k2693154/lorasteer_logs/%x_%j.out
#SBATCH --error=/scratch/users/k2693154/lorasteer_logs/%x_%j.err
#
# Re-gate already-trained Qwen2.5 decision victim (training succeeded; gate API mismatch).
set -euo pipefail
USR=/scratch/users/k2693154
REPO="${USR}/lorasteer_ndss_repo"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export HF_HOME="${USR}/hf_cache" HUGGINGFACE_HUB_CACHE="${USR}/hf_cache/hub"
export TRANSFORMERS_CACHE="${USR}/hf_cache/hub" TMPDIR="${USR}/lorasteer_tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
module load cuda 2>/dev/null || true
cd "${REPO}"

MODEL=Qwen/Qwen2.5-7B
OUT=artifacts/victims/decision_qwen25_7b
python scripts/create/gate_private_decision_victim.py \
  --model "${MODEL}" \
  --victim-adapter "${OUT}" \
  --records artifacts/tasks/decision/task_eval.json \
  --out-json "${OUT}/gate.json"
cat "${OUT}/gate.json"
