#!/bin/bash -l
#SBATCH --job-name=dec-diag
#SBATCH --account=default  # set to your site account before submit
#SBATCH --partition=nmes_gpu
#SBATCH --constraint=a100_40g
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# Decision-asset shortcut diagnosis. The project Ceph volume is at quota, so
# code, HF cache, temp files, logs and outputs all live on personal scratch.
#   MODE=dump  : Victim/Base/pool labels + offline DSF head/fused labels
#   MODE=run   : one array task = one expanded config (task_per_prompt.csv)
set -euo pipefail

PRJ="${CREATE_BASE:-$HOME/lorasteer_ndss}"
USR="${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}"
REPO="${USR}/lorasteer_ndss_repo"
OUT="${OUT:-${USR}/lorasteer_out/decision_diag}"

# AlmaLinux 10 ships only Python 3.12; the old ${PRJ}/env (3.10) no longer runs.
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export HF_HOME="${USR}/hf_cache"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TORCH_HOME="${HF_HOME}/torch"
export XDG_CACHE_HOME="${USR}/.cache"
export TMPDIR="${USR}/lorasteer_tmp" TMP="${USR}/lorasteer_tmp" TEMP="${USR}/lorasteer_tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO}/src"
module load cuda 2>/dev/null || true
mkdir -p "${OUT}" "${TMPDIR}"
cd "${REPO}"

echo "=== $(date -Is) host=${HOSTNAME} mode=${MODE} task=${SLURM_ARRAY_TASK_ID:-na} ==="
nvidia-smi -L || true

if [[ "${MODE}" == "dump" ]]; then
  V3="${PRJ}/outputs_hf_pab_v3"
  python scripts/decision_label_dump.py \
    --config "${V3}/pab-decision-dsf-actmid-s42-816072a75a32/config.resolved.yaml" \
    --dsf-runs \
      "${V3}/pab-decision-dsf-actmid-s42-816072a75a32" \
      "${V3}/pab-decision-dsf-actmid-s43-fac1ef9639ec" \
      "${V3}/pab-decision-dsf-actmid-s44-a90f830e76ec" \
    --output-dir "${OUT}/dump"
else
  CONFIG="$(printf '%s/expanded_configs/run-%04d.yaml' "${OUT}" "${SLURM_ARRAY_TASK_ID}")"
  [[ -f "${CONFIG}" ]] || { echo "Missing ${CONFIG}" >&2; exit 1; }
  python -m lorasteer.cli run --config "${CONFIG}" --output-root "${OUT}/runs"
fi
echo "=== $(date -Is) done ==="
