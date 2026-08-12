#!/usr/bin/env bash
set -euo pipefail
# Suite execution is idempotent: completed runs have DONE.json and are skipped;
# interrupted runs load checkpoints/latest.pt and continue from the saved cursor.
exec "$(dirname "$0")/run_all.sh" "${1:-outputs_hf}"
