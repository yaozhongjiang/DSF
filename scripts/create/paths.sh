#!/usr/bin/env bash
# Cluster path helpers for anonymous artifact.
# Override via env; no site account IDs or volume UUIDs are embedded.
set -euo pipefail
: "${USER:=$(id -un)}"
: "${CREATE_BASE:=${LORASTEER_CREATE_BASE:-$HOME/lorasteer_ndss}}"
: "${LORASTEER_USER_SCRATCH:=${LORASTEER_USER_SCRATCH:-$HOME/lorasteer_scratch}}"
: "${LORASTEER_LOGS:=${CREATE_BASE}/logs}"
export CREATE_BASE LORASTEER_USER_SCRATCH LORASTEER_LOGS
