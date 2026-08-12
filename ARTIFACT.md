# Artifact map

This repository implements the complete experiment scaffold described in the paper:

- **LoRA-Steer**: cache-aware antithetic probing, direction-guided initialization, and budgeted fitting.
- **FVCCD**: full-vocabulary-coupled candidate distillation.
- **DSF**: Dual-Specialist Fusion ranking module (ActMid is the selected development profile).
- **SPWR**: scale-preserving winner refinement (pipeline ablation / prior baseline).
- **Baselines**: same-base KD, random-query KD, entropy-active KD, standard zeroth-order optimization, pairwise/listwise KD, and Active KD+pairwise.
- **BEAD**: TACM features, EMA session risk, hysteretic AADR state transitions, CBVE score transformation, low-information escalation, and adaptive averaging.
- **PrivateAssetBench**: decision / policy / style assets with Private Utility Recovery (PUR).
- **Evidence suites**: development and locked sets, offset-invariant calibration metrics, probing allocation, budget/split/rank/exposure sensitivity, base mismatch, real task adapters, matched-utility defenses, network emulation, negative-result variants, prompt/decoding robustness, and long-horizon detection.

**Reproduction entrypoint:** [REPRODUCE.md](REPRODUCE.md) and `scripts/reproduce.sh`.
`paper/experiment_map.yaml` maps each paper table or figure to its suite and post-processing command.

## Resumption contract

Every main run has:

- `config.resolved.yaml`: immutable resolved configuration;
- `oracle.sqlite`: response cache and logical-call ledger;
- `state.json`: human-readable stage/cursor state;
- `checkpoints/latest.pt`: adapter, optimizer, RNG, probing accumulator, and next minibatch cursor;
- `DONE.json`: completion marker.

Re-running the same configuration is idempotent. A completed run is skipped. An interrupted run resumes from the exact saved stage/epoch/minibatch cursor. Victim responses already present in the cache are not queried again. `SIGINT` and `SIGTERM` trigger an atomic checkpoint before exit.

## Hosted endpoint safety

The optional hosted oracle is intentionally disabled unless both conditions hold:

1. `acknowledge_owned_endpoint: true` in the config; and
2. `LORASTEER_AUTHORIZED_ENDPOINT=1` in the environment.

No public provider URL or third-party target is embedded. Hosted validation is restricted to an author-owned or explicitly authorized adapter endpoint.
