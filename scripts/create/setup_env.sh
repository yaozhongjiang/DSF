#!/usr/bin/env bash
# Bootstrap Python env on CREATE scratch. Run inside an interactive CPU allocation:
#   srun -p cpu --mem=32G --cpus-per-task=8 --time=02:00:00 --pty bash -l
set -euo pipefail

USER_ID="${USER}"
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.sh"
BASE="${CREATE_BASE:-${CEPH_PRJ_INF_DU}/${USER_ID}/lorasteer_ndss}"
REPO="${BASE}/repo"
ENV_PREFIX="${BASE}/env"
HF_HOME="${BASE}/hf_cache"

mkdir -p "${BASE}" "${HF_HOME}" "$(dirname "${ENV_PREFIX}")" "${BASE}/pip_cache" "${BASE}/tmp" "${BASE}/.cache"
export PIP_CACHE_DIR="${BASE}/pip_cache"
export TMPDIR="${BASE}/tmp"
export TMP="${BASE}/tmp"
export TEMP="${BASE}/tmp"
export XDG_CACHE_HOME="${BASE}/.cache"
export HOME_OVERRIDE_NOTE="pip/tmp redirected to ${BASE}"
cd "${REPO}"

if type module >/dev/null 2>&1; then
  module load anaconda3/2022.10-gcc-13.2.0 2>/dev/null || module load anaconda3 || true
  module load cuda 2>/dev/null || true
fi

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
  python3 -m venv "${ENV_PREFIX}"
fi
# shellcheck disable=SC1091
source "${ENV_PREFIX}/bin/activate"
python -m pip install --upgrade pip wheel setuptools

# PyTorch CUDA wheel (CREATE A100). Adjust cu version if needed after `nvidia-smi`.
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  'torch>=2.2,<3'

# Install HF deps without letting pip replace the CUDA torch build.
python -m pip install --no-build-isolation -e '.[hf,hosted,privacy]' \
  --cache-dir "${PIP_CACHE_DIR}"
# Re-assert CUDA torch after dependency resolution.
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  --force-reinstall --no-deps 'torch==2.5.1+cu121' || \
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  --force-reinstall 'torch>=2.2,<3'

cat > "${BASE}/env.sh" <<EOF
# Source before jobs: source ${BASE}/env.sh
export CREATE_BASE="${BASE}"
export HF_HOME="${HF_HOME}"
export TRANSFORMERS_CACHE="\${HF_HOME}/transformers"
export HF_DATASETS_CACHE="\${HF_HOME}/datasets"
export HUGGINGFACE_HUB_CACHE="\${HF_HOME}/hub"
export TORCH_HOME="\${HF_HOME}/torch"
export PIP_CACHE_DIR="${BASE}/pip_cache"
export TMPDIR="${BASE}/tmp"
export TMP="${BASE}/tmp"
export TEMP="${BASE}/tmp"
export XDG_CACHE_HOME="${BASE}/.cache"
export PATH="${ENV_PREFIX}/bin:\$PATH"
export PYTHONUNBUFFERED=1
# shellcheck disable=SC1091
source "${ENV_PREFIX}/bin/activate"
EOF

echo "Environment ready. Next: source ${BASE}/env.sh"
