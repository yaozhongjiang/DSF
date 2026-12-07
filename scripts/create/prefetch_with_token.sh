#!/usr/bin/env bash
# Create a private token file on CREATE (do NOT commit this file).
# Usage on CREATE:
#   mkdir -p $HOME/lorasteer_ndss/secrets
#   nano $HOME/lorasteer_ndss/secrets/hf_token
#   # paste token only, one line, then:
#   chmod 600 $HOME/lorasteer_ndss/secrets/hf_token
#   bash scripts/create/prefetch_with_token.sh
set -euo pipefail
BASE="${CREATE_BASE:-/scratch/prj/inf_du/${USER}/lorasteer_ndss}"
TOKEN_FILE="${BASE}/secrets/hf_token"
# shellcheck disable=SC1091
source "${BASE}/env.sh"
if [[ -f "${TOKEN_FILE}" ]]; then
  export HF_TOKEN
  HF_TOKEN="$(tr -d ' \n\r' < "${TOKEN_FILE}")"
  export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
else
  echo "Missing ${TOKEN_FILE}" >&2
  exit 1
fi
bash "${BASE}/repo/scripts/create/prefetch_models.sh"
