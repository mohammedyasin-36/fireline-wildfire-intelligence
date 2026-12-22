# FIRELINE & THE BLACKOUT — Stage 10 Final Quantitative Evaluation Report

- Generated: `2026-12-22T14:04:17+00:00`
- Stage 10 Verification Checks: **PASSED** (`15 / 15` checks — mix of direct runtime probes, artifact checks, and prior experiment reports; run `tests/*.py` separately for full suite proof)
- Official `U1..U6` Constraints Preserved: **True**
- Blind Scenario Disclosure: BLIND01 and BLIND02 ground-truth labels are not provided in the official ZIP; zero blind accuracy is claimed.

## Methodological Disclosures
- **Physics Simulation**: Physics-informed, semi-empirical wildfire propagation simulation approximations. Heuristic constants in core/sim.py (0.23, 2.3, 0.055, 0.115) are not fitted to physical field burns; THE BLACKOUT logistic CA uses historical_transitions.csv fit plus CAL01 [18, 30, 42] tuning.
- **Resource Semantics**: Operational rules interpreting capacity_cells as extinguished cells inside a 3x3 tactical reach followed by stationary cooldown before capacity reset are explicit simulation assumptions, not official organiser specifications.
- **Containment Horizon**: Strategies reduced burned area across benchmarks, but `contained=False` within the 720-min window for mid-fire dispatch.
- **Optimiser vs Nearest-Unit Baseline**: Hungarian optimisation beats no-intervention on 6/6 scenarios, but does NOT consistently outperform the nearest-unit baseline: it lowers burned area on 3/6 scenarios (2/3 full-obs, 1/3 partial-obs), lowers Objective J on 2/6 scenarios (2/3 full-obs, 0/3 partial-obs), and travels farther on 6/6 scenarios.

## Stage 10 Gate Checks & Evidence Strength
- `1_grid_integrity_4096`: **PASS** — *report_artifact_check (spatial_integrity_report.json)*
- `2_grid_mapping_C2015`: **PASS** — *direct_runtime_check (rc_to_cell_id)*
- `3_duplicate_handling`: **PASS** — *direct_runtime_check (exact row + key deduplication on cleaned CSVs)*
- `4_unit_conversion`: **PASS** — *report_artifact_check (data_quality_report.csv)*
- `5_invalid_thermal_rejected`: **PASS** — *report_artifact_check (data_quality_report.csv)*
- `6_late_packet_excluded`: **PASS** — *prior_experiment_evidence (stage5_redteam_report.json + stage3d_redteam_validation.json)*
- `7_conflicting_sensors_detected`: **PASS** — *prior_experiment_evidence (stage5_redteam_report.json)*
- `8_fire_state_update_valid`: **PASS** — *prior_experiment_evidence (stage5_redteam_report.json)*
- `9_resource_constraints_immutable`: **PASS** — *direct_runtime_check (load_official_resources vs official specs)*
- `10_cooldown_and_capacity_enforced`: **PASS** — *direct_runtime_probe (live Stage6MultiAgentSystem capacity exhaustion + cooldown lockout + reset)*
- `11_offline_zero_internet`: **PASS** — *prior_benchmark_metadata (stage5_runtime_benchmark.json; OS networking not disabled inside this check)*
- `12_local_model_loading`: **PASS** — *direct_runtime_probe (joblib.load + CAL01 t=30 4,096-row inference)*
- `13_forecast_30m_60m_valid`: **PASS** — *direct_runtime_check (Stage 8 CSV row counts, NaN/range, dup keys, 206 rock cells == 0.0)*
- `14a_benchmark_integrity_fair`: **PASS** — *report_artifact_check (all 4 policies present with 6 immutable units across CAL01/BLIND01/BLIND02)*
- `14b_baseline_vs_optimised_reported`: **PASS** — *report_artifact_check (explicit wins/losses/trade-offs vs baseline_nearest; does NOT claim universal superiority)*

## Stage 7 Mid-Fire `t=18` Comparison: `baseline_nearest` vs `hungarian_optimised`

| Obs Mode | Scenario | None (ha) | Nearest (ha) | Hungarian (ha) | ΔArea (ha) | Nearest (km) | Hungarian (km) | ΔDist (km) | Nearest J | Hungarian J | Contained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `full_obs_t18` | `CAL01` | 3519 | 1890 | 2529 | +639 | 77.426 | 84.082 | +6.656 | 2620.70 | 3342.33 | False |
| `full_obs_t18` | `BLIND01` | 3468 | 2918 | 2096 | -822 | 51.369 | 98.578 | +47.209 | 3576.98 | 2934.81 | False |
| `full_obs_t18` | `BLIND02` | 3507 | 2566 | 2122 | -444 | 66.322 | 99.095 | +32.773 | 3267.29 | 2970.38 | False |
| `blackout_partial_obs_t18` | `CAL01` | 3519 | 3334 | 3295 | -39 | 73.114 | 96.064 | +22.950 | 3992.46 | 4054.76 | False |
| `blackout_partial_obs_t18` | `BLIND01` | 3468 | 2793 | 3121 | +328 | 75.612 | 93.508 | +17.896 | 3450.95 | 3893.03 | False |
| `blackout_partial_obs_t18` | `BLIND02` | 3507 | 3231 | 3406 | +175 | 66.358 | 100.299 | +33.941 | 3884.93 | 4183.20 | False |

## CAL01 Holdout `[54, 66]` Direct Evaluation of Stage 8 Export CSV (`stage8_blackout_cal01_predictions.csv`)
- `burning_now` (fit thr `0.275`): AUC `0.8775`, PR-AUC `0.3434`, F1 `0.4139`, Brier `0.07217`
- `affected_now` (fit thr `0.5`): AUC `0.9711`, PR-AUC `0.9795`, F1 `0.9286`, Brier `0.06532`
- `new_affected_3` (fit thr `0.125`): AUC `0.838`, PR-AUC `0.1687`, Precision `0.1817`, Recall `0.2842`, F1 `0.2217`, Brier `0.05065`
- `new_affected_6` (fit thr `0.2`): AUC `0.8697`, PR-AUC `0.3338`, Precision `0.356`, Recall `0.4465`, F1 `0.3962`, Brier `0.07721`
