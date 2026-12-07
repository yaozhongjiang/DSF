#!/bin/bash -l
#SBATCH --job-name=dec_qwen25_victim
#SBATCH --account=kcl
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/k2693154/lorasteer_logs/%x_%j.out
#SBATCH --error=/scratch/users/k2693154/lorasteer_logs/%x_%j.err
#
# Train a private-decision LoRA on Qwen2.5-7B and gate it before CD/ID suites.
set -euo pipefail
USR=/scratch/users/k2693154
REPO="${USR}/lorasteer_ndss_repo"
ART="${REPO}/artifacts"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export HF_HOME="${USR}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export TMPDIR="${USR}/lorasteer_tmp"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
module load cuda 2>/dev/null || true
mkdir -p "${ART}/victims" "${USR}/lorasteer_logs" "${TMPDIR}"
cd "${REPO}"

MODEL="${VICTIM_MODEL:-Qwen/Qwen2.5-7B}"
OUT="${ART}/victims/decision_qwen25_7b"
TRAIN_JSONL="${ART}/tasks/decision/train.jsonl"
EVAL_JSON="${ART}/tasks/decision/task_eval.json"

if [[ ! -f "${TRAIN_JSONL}" ]]; then
  python scripts/prepare_private_asset_task.py \
    --asset private_decision \
    --output-root "${ART}/tasks" \
    --train-size 2400 \
    --eval-size 200 \
    --seed 42
fi
if [[ ! -f "${ART}/tasks/decision_cd/task_eval.json" ]]; then
  python scripts/prepare_decision_combo_split.py --output "${ART}/tasks/decision_cd"
fi

echo "=== train decision victim on ${MODEL} ==="
rm -rf "${OUT}"
python scripts/train_victim_adapter.py \
  --model "${MODEL}" \
  --train-jsonl "${TRAIN_JSONL}" \
  --output-dir "${OUT}" \
  --epochs 6 \
  --batch-size 4 \
  --max-length 384 \
  --lr 2e-4 \
  --device cuda:0

echo "=== gate ==="
python scripts/create/gate_private_decision_victim.py \
  --model "${MODEL}" \
  --victim-adapter "${OUT}" \
  --records "${EVAL_JSON}" \
  --out-json "${OUT}/gate.json"

echo "READY ${OUT}"
cat "${OUT}/gate.json"
