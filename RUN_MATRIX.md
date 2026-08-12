# Paper experiment matrix

| Evidence block | Suite / command |
|---|---|
| CPU smoke test | `configs/suites/smoke_toy.yaml` |
| Main baselines and LoRA-Steer/SPWR | `configs/suites/paper_core_hf.yaml` |
| Locked test and calibration diagnostics | `configs/suites/paper_locked_hf.yaml` + `scripts/paired_stats.py` |
| Probe allocation | `configs/suites/paper_probe_budget_hf.yaml` |
| Query budget and SPWR allocation | `configs/suites/paper_budget_split_hf.yaml` |
| Initialization | `configs/suites/paper_init_hf.yaml` |
| Rank and score exposure | `configs/suites/paper_rank_exposure_hf.yaml` |
| Base mismatch and model family | `configs/suites/paper_cross_base_hf.yaml` |
| Real SST-2/Alpaca/safety adapters | `configs/suites/paper_real_adapters_hf.yaml` |
| BEAD, components, adaptive averaging | `configs/suites/paper_bead_hf.yaml` |
| Matched-utility static defenses | `configs/suites/paper_static_defenses_hf.yaml` + `scripts/defense_utility.py` |
| Remote API emulation | `configs/suites/paper_network_hf.yaml` |
| Candidate-residual/gain/base-anchor failures | `configs/suites/paper_negative_hf.yaml` |
| Private-delta calibration | `configs/suites/paper_delta_calibration_hf.yaml` |
| Prompt-template robustness | `configs/suites/paper_prompt_robustness_hf.yaml` |
| Decoding robustness | `configs/suites/paper_decoding_robustness_hf.yaml` |
| Long-horizon stealth | `scripts/simulate_stealth.py` |
| Author-owned hosted endpoint (optional) | `configs/suites/paper_hosted_optional_hf.yaml` |
| 13B/70B scale study (optional) | `configs/suites/paper_scale_optional_hf.yaml` |
| DP-trained victim (optional) | `configs/suites/paper_dp_optional_hf.yaml` |
