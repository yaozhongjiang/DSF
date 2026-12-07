#!/bin/bash -l
#SBATCH --job-name=dec_wide_victim
#SBATCH --account=kcl
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/users/k2693154/lorasteer_logs/%x_%j.out
#SBATCH --error=/scratch/users/k2693154/lorasteer_logs/%x_%j.err
#
# Train the wide decision victim (lorasteer.data.wide_decision) on Llama-2-7B and gate it
# on its standard evaluation set and on the shared natural-coverage evaluation set
# (victim accuracy >= 0.98 on both). A gate failure exits non-zero, so the attack array
# submitted with --dependency=afterok never starts on a bad victim.
# VARIANT=exceptions trains the contrast victim (decision_wide_exc) and adds a gate on the
# exception cells alone (victim accuracy >= 0.95).
# VICTIM_MODEL/VICTIM_TAG train on another base into decision_wide${SFX}${VICTIM_TAG}.
# SKIP_TRAIN=1 gates an already-trained adapter; GATE_DTYPE sets the inference dtype of the
# gates (bfloat16 for adapters on the MLP projections, whose fp16 activations overflow).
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
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
module load cuda 2>/dev/null || true
mkdir -p "${ART}/victims" "${TMPDIR}"
cd "${REPO}"

MODEL="${VICTIM_MODEL:-NousResearch/Llama-2-7b-hf}"
SFX=""
if [[ "${VARIANT:-class}" == "exceptions" ]]; then SFX="_exc"; fi
OUT="${ART}/victims/decision_wide${SFX}${VICTIM_TAG:-}"
TASK="${ART}/tasks/decision_wide${SFX}"
NAT="${ART}/tasks/decision_wide${SFX}_natural"

GD="${GATE_DTYPE:-float16}"
if [[ -z "${SKIP_TRAIN:-}" ]]; then
echo "=== $(date -Is) train wide decision victim on ${MODEL} ==="
rm -rf "${OUT}"
python scripts/train_victim_adapter.py \
  --model "${MODEL}" \
  --train-jsonl "${TASK}/train.jsonl" \
  --output-dir "${OUT}" \
  --epochs "${EPOCHS:-8}" \
  --batch-size 4 \
  --max-length 384 \
  --lr "${LR:-1e-4}" \
  --rank "${RANK:-8}" --alpha "${ALPHA:-16}" \
  --target-modules ${TARGETS:-q_proj v_proj} \
  --device cuda:0
else
  [[ -f "${OUT}/TRAINING_DONE" ]] || { echo "SKIP_TRAIN set but no trained adapter in ${OUT}"; exit 1; }
  echo "=== $(date -Is) SKIP_TRAIN: gating existing adapter ${OUT} (dtype ${GD}) ==="
fi

echo "=== $(date -Is) gate: standard eval ==="
python scripts/create/gate_private_decision_victim.py \
  --model "${MODEL}" --victim-adapter "${OUT}" --dtype "${GD}" \
  --records "${TASK}/task_eval.json" \
  --min-victim-acc 0.98 --max-base-victim-agree 1.0 \
  --out-json "${OUT}/gate.json"

echo "=== $(date -Is) gate: shared natural-coverage eval ==="
python scripts/create/gate_private_decision_victim.py \
  --model "${MODEL}" --victim-adapter "${OUT}" --dtype "${GD}" \
  --records "${NAT}/shared_eval.json" \
  --min-victim-acc 0.98 --max-base-victim-agree 1.0 \
  --out-json "${OUT}/gate_shared_eval.json"

if [[ -n "${SFX}" ]]; then
  echo "=== $(date -Is) gate: exception cells ==="
  python scripts/create/gate_private_decision_victim.py \
    --model "${MODEL}" --victim-adapter "${OUT}" --dtype "${GD}" \
    --records "${TASK}/task_eval_exceptions.json" \
    --min-victim-acc 0.95 --max-base-victim-agree 1.0 \
    --out-json "${OUT}/gate_exceptions.json"
fi

echo "READY ${OUT} $(date -Is)"
cat "${OUT}"/gate*.json
