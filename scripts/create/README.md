# Cluster HPC — LoRA-Steer full paper runs

Target: institutional Slurm GPU cluster (configure SSH host/login locally).
This anonymous review artifact contains **no account IDs, volume UUIDs, or site portal URLs**.

## Resource profile (matches paper hardware claims)

| Item | Paper claim | Typical cluster mapping |
|---|---|---|
| GPU | 4× A100 80GB | A100 40GB (victim+proxy on 2 cards; 7B FP16 fits) |
| Per job | victim `cuda:0`, proxy `cuda:1` | `--gres=gpu:2` |
| Concurrent GPUs / user | — | site-dependent |
| Wall time | — | use checkpoints + resubmit |
| Storage | — | project scratch via `$CREATE_BASE` (never login-node `$HOME` for large caches) |

Primary matrix ≈ **299** resumable runs (optional scale/DP/hosted ≈ +15).

## Environment

```bash
export CREATE_BASE=/path/to/lorasteer_ndss   # code + outputs root on the cluster
export LORASTEER_USER_SCRATCH=/path/to/scratch
export LORASTEER_LOGS=$CREATE_BASE/logs
```

Layout:

```text
$CREATE_BASE/
  repo/                 # synced code
  env/                  # venv prefix
  hf_cache/             # HF_HOME (models + datasets)
  outputs_hf/           # experiment outputs + expanded_configs/
  logs/
```

Sync from laptop (after configuring `CREATE_HOST` / `CREATE_USER` / `CREATE_BASE`):

```bash
bash scripts/create/sync.sh
```

Submit suites with `scripts/create/submit_suite_personal.sh` or site-local wrappers.
SBATCH scripts read `$CREATE_BASE` / `$USER`; set `--account` / `--partition` to your site values before submission.
