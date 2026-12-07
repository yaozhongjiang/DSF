#!/usr/bin/env bash
# Per-case verification (CPU only, a few minutes): value substitution on all LOFO groups
# and exact shared-index intervals for the CD and claims rows.
# Run from the cluster repo root, on the login node or wrapped in sbatch:
#   bash scripts/create/run_per_case_verification.sh
#   sbatch --cpus-per-task=4 --mem=16G --time=01:00:00 --wrap "bash scripts/create/run_per_case_verification.sh"
# Groups whose runs are not there yet (e.g. the numeric control while it is running)
# are reported as missing; rerun with --groups to finish them later:
#   LOFO_GROUPS="numeric_control" CI_GROUPS="" bash scripts/create/run_per_case_verification.sh
set -uo pipefail
USR="${LORASTEER_USER_SCRATCH:-/scratch/users/$USER}"
REPO="${LORASTEER_REPO:-${USR}/lorasteer_ndss_repo}"
export LORASTEER_SCRATCH="${LORASTEER_SCRATCH:-${USR}/lorasteer_out}"
export LORASTEER_ARTIFACTS="${LORASTEER_ARTIFACTS:-${REPO}/artifacts}"
# shellcheck disable=SC1091
source "${USR}/lorasteer_env312/bin/activate"
export PYTHONPATH="${REPO}/src" PYTHONDONTWRITEBYTECODE=1
cd "${REPO}"

status=0
# LOFO_GROUPS / CI_GROUPS may be comma- or space-separated; expand to argv words.
# shellcheck disable=SC2086
echo "=== (A) value substitution, per case ==="
if [[ -n "${LOFO_GROUPS:-}" ]]; then
  # shellcheck disable=SC2206
  _lofo_groups=(${LOFO_GROUPS//,/ })
  python scripts/verify_lofo_substitution.py --groups "${_lofo_groups[@]}" || status=1
else
  python scripts/verify_lofo_substitution.py || status=1
fi
if [[ "${CI_GROUPS-unset}" != "" ]]; then
  echo "=== (B) exact shared-index intervals ==="
  if [[ -n "${CI_GROUPS:-}" ]]; then
    # shellcheck disable=SC2206
    _ci_groups=(${CI_GROUPS//,/ })
    python scripts/exact_shared_ci.py --groups "${_ci_groups[@]}" || status=1
  else
    python scripts/exact_shared_ci.py || status=1
  fi
fi
echo "outputs: paper/generated/sp27_gapfill/{lofo_substitution_per_case,ba_ci_exact_shared}.json"
exit "${status}"
