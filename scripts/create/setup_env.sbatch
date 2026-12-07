#!/bin/bash -l
#SBATCH --job-name=lorasteer-setup
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/setup_%j.out
#SBATCH --error=/scratch/prj/inf_du/%u/lorasteer_ndss/logs/setup_%j.err

set -euo pipefail
BASE="${CREATE_BASE:-${CREATE_BASE:-$HOME/lorasteer_ndss}/../lorasteer_ndss}"
mkdir -p "${BASE}/logs"
bash "${BASE}/repo/scripts/create/setup_env.sh"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
cd "${BASE}/repo"
python -m lorasteer.cli prepare-prompts --root data/prompt_sets || true
echo "SETUP_OK $(date -Is)"
