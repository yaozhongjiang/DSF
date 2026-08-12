#!/usr/bin/env bash
# Build a portable release tree (no weights, no outputs, no site paths).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d)"
OUT="${1:-${ROOT}/../LoRADSF_release_${STAMP}}"
OUT="$(mkdir -p "$(dirname "$OUT")" && cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"

echo "Packing release into ${OUT}"
rm -rf "${OUT}"
mkdir -p "${OUT}"

rsync -a \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '*.egg-info/' \
  --exclude 'outputs*/' \
  --exclude 'artifacts/' \
  --exclude '.env' \
  --exclude '*.sqlite' \
  --exclude '*.pt' \
  --exclude '*.safetensors' \
  --exclude '.DS_Store' \
  --exclude 'paper/generated/' \
  --exclude 'paper/*.tex' \
  --exclude 'paper/*.pdf' \
  --exclude 'paper/*.aux' \
  --exclude 'paper/*.log' \
  --exclude 'paper/*.out' \
  --exclude 'paper/*.bbl' \
  --exclude 'paper/*.blg' \
  --exclude 'scripts/create/' \
  "${ROOT}/" "${OUT}/"

# Keep a stub pointing operators at OPS_NOTE without shipping site scripts.
mkdir -p "${OUT}/scripts/create"
cat > "${OUT}/scripts/create/README.md" <<'EOF'
Author cluster helpers are omitted from the portable release.

Use `scripts/reproduce.sh` and `REPRODUCE.md` at the repository root.
EOF

# Refresh file manifest for the packed tree.
(
  cd "${OUT}"
  find . -type f \
    ! -path './.git/*' \
    ! -name '.DS_Store' \
    | sort \
    | while read -r f; do
        if command -v shasum >/dev/null 2>&1; then
          shasum -a 256 "$f"
        else
          sha256sum "$f"
        fi
      done > MANIFEST_SHA256.txt
)

# Archive
ARCHIVE="${OUT}.tar.gz"
tar -C "$(dirname "${OUT}")" -czf "${ARCHIVE}" "$(basename "${OUT}")"
echo "Wrote ${OUT}"
echo "Wrote ${ARCHIVE}"
du -sh "${OUT}" "${ARCHIVE}"
