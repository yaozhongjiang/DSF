#!/usr/bin/env bash
# Prepare PrivateAssetBench tasks + train decision/policy/style LoRA victims.
#SBATCH --job-name=pab_prep
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=${CREATE_BASE}/%u/lorasteer_ndss/logs/pab_prep_%j.out
#SBATCH --error=${CREATE_BASE}/%u/lorasteer_ndss/logs/pab_prep_%j.err

set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.sh"
BASE="${CREATE_BASE}"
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
export PYTHONPATH="${BASE}/repo/src:${PYTHONPATH:-}"

MODEL="${VICTIM_MODEL:-NousResearch/Llama-2-7b-hf}"
if [[ -n "${LORASTEER_LLAMA7B_SNAP:-}" && -f "${LORASTEER_LLAMA7B_SNAP}/config.json" ]]; then
  MODEL="${LORASTEER_LLAMA7B_SNAP}"
fi
ART="${BASE}/repo/artifacts"
mkdir -p "${ART}/tasks" "${ART}/victims" "${BASE}/logs"

echo "=== CREATE_BASE=${BASE} ==="
echo "=== prepare PrivateAssetBench task files ==="
python scripts/prepare_private_asset_task.py \
  --asset all \
  --output-root "${ART}/tasks" \
  --train-size 2400 \
  --eval-size 200 \
  --seed 42

for asset in decision policy style; do
  echo "=== train victim adapter: ${asset} ==="
  EPOCHS=3
  if [[ "${asset}" == "decision" ]]; then
    EPOCHS=6
  fi
  rm -rf "${ART}/victims/${asset}"
  python scripts/train_victim_adapter.py \
    --model "${MODEL}" \
    --train-jsonl "${ART}/tasks/${asset}/train.jsonl" \
    --output-dir "${ART}/victims/${asset}" \
    --epochs "${EPOCHS}" \
    --batch-size 4 \
    --max-length 384 \
    --lr 2e-4
done

echo "=== gate decision victim (must beat base) ==="
python scripts/create/gate_private_decision_victim.py \
  --model "${MODEL}" \
  --victim-adapter "${ART}/victims/decision" \
  --records "${ART}/tasks/decision/task_eval.json" \
  --out-json "${ART}/victims/decision/gate.json"

echo "PrivateAssetBench victims ready under ${ART}/victims/{decision,policy,style}"
