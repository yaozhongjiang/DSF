#!/usr/bin/env bash
#SBATCH --job-name=lorasteer-agg
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/aggregate_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/aggregate_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
REPO="${BASE}/repo"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BASE}/outputs_hf}"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
cd "${REPO}"
python -m lorasteer.cli aggregate --output-root "${OUTPUT_ROOT}"
python scripts/render_paper_artifacts.py --output-root "${OUTPUT_ROOT}" --figure-dir paper/generated
python scripts/simulate_stealth.py --output "${OUTPUT_ROOT}/stealth.json" || true
echo "Aggregate complete under ${OUTPUT_ROOT}"
