# Validation record

The repository was validated in the build environment on 2026-07-23.

## Commands

```bash
python -m compileall -q src scripts tests
PYTHONPATH=src pytest -q
PYTHONPATH=src python -m lorasteer.cli suite \
  --suite configs/suites/smoke_toy.yaml \
  --output-root /tmp/lorasteer_smoke \
  --keep-going
PYTHONPATH=src python -m lorasteer.cli aggregate \
  --output-root /tmp/lorasteer_smoke
```

## Scope of validation

- CPU-only end-to-end execution with the toy backend.
- Same-base KD, pairwise KD, LoRA-Steer, and LoRA-Steer+SPWR.
- Persistent SQLite oracle cache and victim-call ledger.
- Atomic checkpoints, run completion markers, aggregation, and prompt-level metrics.
- Unit tests for losses, BEAD, caching, checkpointing, statistics, and smoke execution.

The Hugging Face paper suites require user-supplied model access, GPU resources, and task data. They were syntax-checked and share the same tested controller/checkpoint paths, but exact paper-scale outputs cannot be validated without those external resources.
