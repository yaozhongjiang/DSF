#!/usr/bin/env bash
set -euo pipefail
BASE="${CREATE_BASE:-$HOME/lorasteer_ndss}"
cd "$BASE/repo"
# shellcheck disable=SC1091
source "$BASE/env.sh"
python scripts/create/build_paper_table_values.py \
  --output-root "$BASE/outputs_hf" \
  --out /tmp/paper_table_values.json
python - <<'PY'
import json
from pathlib import Path
d=json.loads(Path('/tmp/paper_table_values.json').read_text())
print('n_rows', d['n_rows'])
print('core SPWR', d['core'].get('lora_steer_spwr'))
print('real keys', list(d.get('real',{})))
for k,v in sorted(d.get('real',{}).items()):
    print(k, {m: (None if v.get(m) is None else [round(v[m][0],4), round(v[m][1],4), v[m][2]]) for m in ['top1','top10','raw','cmse','kl','task']})
PY
