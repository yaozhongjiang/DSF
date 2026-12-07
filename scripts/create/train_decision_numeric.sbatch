#!/bin/bash -l
#SBATCH --job-name=dec_numeric_victim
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
# Train the numeric-score decision victim (lorasteer.data.numeric_decision) on Llama-2-7B
# and gate it: standard eval (victim acc >= 0.85, U(B,V) <= 0.65) and every LOFO eval set
# (victim acc >= 0.98, base gap not checked). Any gate failure exits non-zero, so the
# attack array submitted with --dependency=afterok never starts on a bad victim.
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
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
module load cuda 2>/dev/null || true
mkdir -p "${ART}/victims" "${USR}/lorasteer_logs" "${TMPDIR}"
cd "${REPO}"

MODEL="${VICTIM_MODEL:-NousResearch/Llama-2-7b-hf}"
OUT="${ART}/victims/decision_numeric"
TASK="${ART}/tasks/decision_numeric"
LOFO="${ART}/tasks/decision_numeric_lofo"

if [[ ! -f "${TASK}/train.jsonl" || ! -f "${LOFO}/index.json" ]]; then
  python scripts/prepare_numeric_decision_task.py --task-root "${ART}/tasks" --lofo-root "${LOFO}"
fi

# Numeric thresholds are harder than the categorical risk rule: 6 epochs only reached
# ~0.80 victim acc (gate needs >=0.85, LOFO gates need >=0.98). Match the denser claims
# recipe — longer SFT at a slightly lower LR — without changing gate thresholds.
echo "=== train numeric decision victim on ${MODEL} ==="
rm -rf "${OUT}"
python scripts/train_victim_adapter.py \
  --model "${MODEL}" \
  --train-jsonl "${TASK}/train.jsonl" \
  --output-dir "${OUT}" \
  --epochs "${EPOCHS:-18}" \
  --batch-size 4 \
  --max-length 384 \
  --lr "${LR:-1e-4}" \
  --device cuda:0

echo "=== gate: standard eval ==="
python scripts/create/gate_private_decision_victim.py \
  --model "${MODEL}" \
  --victim-adapter "${OUT}" \
  --records "${TASK}/task_eval.json" \
  --out-json "${OUT}/gate.json"

for d in "${LOFO}"/lofo_*; do
  echo "=== gate: $(basename "${d}") ==="
  python scripts/create/gate_private_decision_victim.py \
    --model "${MODEL}" \
    --victim-adapter "${OUT}" \
    --records "${d}/task_eval.json" \
    --min-victim-acc 0.98 \
    --max-base-victim-agree 1.0 \
    --out-json "${OUT}/gate_$(basename "${d}").json"
done

echo "READY ${OUT}"
cat "${OUT}"/gate*.json
