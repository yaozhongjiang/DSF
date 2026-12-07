#!/usr/bin/env bash
# Sync lorasteer_ndss → CREATE scratch (excludes local outputs/venvs).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_HOST="${CREATE_HOST:-create}"
REMOTE_USER="${CREATE_USER:-$USER}"
REMOTE_BASE="${CREATE_BASE:-$HOME/lorasteer_ndss}"

ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_BASE}/repo' '${REMOTE_BASE}/logs' '${REMOTE_BASE}/outputs_hf' '${REMOTE_BASE}/hf_cache' '${REMOTE_BASE}/env'"

rsync -avz --delete \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache/' \
  --exclude 'outputs_*/' \
  --exclude 'artifacts/' \
  --exclude '.git/' \
  "${ROOT}/" \
  "${REMOTE_HOST}:${REMOTE_BASE}/repo/"

echo "Synced to ${REMOTE_HOST}:${REMOTE_BASE}/repo"
