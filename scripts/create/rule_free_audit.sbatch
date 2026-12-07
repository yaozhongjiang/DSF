#!/bin/bash -l
#SBATCH --job-name=rule_free_audit
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Rule-free audit (reviewer M4): rebuild the value-substitution baselines from
# endpoint answers only and check that the per-run verdicts match the rule-derived ones.
# The account comes from $SBATCH_ACCOUNT (sbatch reads it natively); no site IDs here.
#
#   sbatch scripts/create/rule_free_audit.sbatch
#
# Endpoint calls: 2,268 for the eleven categorical LOFO splits (216 per split, 162 for
# seller), 648 for the three Qwen2.5 region splits, 2,376 for the numeric control;
# a few minutes of A100 time in total. Outputs land in results/rule_free/.
set -euo pipefail
USR="${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export HF_HOME="${USR}/hf_cache" HUGGINGFACE_HUB_CACHE="${USR}/hf_cache/hub" TRANSFORMERS_CACHE="${USR}/hf_cache/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="${USR}/lorasteer_tmp"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LORASTEER_SCRATCH="${LORASTEER_SCRATCH:-${USR}/lorasteer_out}"
module load cuda 2>/dev/null || true
cd "${REPO}"
mkdir -p results/rule_free logs "${TMPDIR}"
ART=artifacts

echo "=== query: Llama-2-7B decision victim, 11 categorical LOFO splits ==="
python scripts/rule_free_audit.py query \
  --model NousResearch/Llama-2-7b-hf --victim-adapter "${ART}/victims/decision" \
  --splits "${ART}/tasks/decision_lofo/lofo_*" --cache results/rule_free/llama_decision.json

echo "=== query: Qwen2.5-7B decision victim, region splits ==="
python scripts/rule_free_audit.py query \
  --model Qwen/Qwen2.5-7B --victim-adapter "${ART}/victims/decision_qwen25_7b" \
  --splits "${ART}/tasks/decision_lofo/lofo_region_*" --cache results/rule_free/qwen_decision.json

echo "=== query: Llama-2-7B numeric victim, numeric LOFO splits ==="
python scripts/rule_free_audit.py query \
  --model NousResearch/Llama-2-7b-hf --victim-adapter "${ART}/victims/decision_numeric" \
  --splits "${ART}/tasks/decision_numeric_lofo/lofo_*" --cache results/rule_free/llama_numeric.json

echo "=== analyze (CPU) ==="
python scripts/rule_free_audit.py analyze --cache results/rule_free/llama_decision.json \
  --groups llama_b3_full llama_region_qseed --out results/rule_free/audit_llama_decision.json
python scripts/rule_free_audit.py analyze --cache results/rule_free/qwen_decision.json \
  --groups qwen_region_qseed --out results/rule_free/audit_qwen_decision.json
python scripts/rule_free_audit.py analyze --cache results/rule_free/llama_numeric.json \
  --groups numeric_control --out results/rule_free/audit_llama_numeric.json
echo "DONE rule-free audit"
