# FIRELINE — Stage 3D: State Estimator Red-Team Validation Report

Environment: Python `3.12.10`, NumPy `2.5.3`, Pandas `3.0.5`, scikit-learn `1.9.0`, SciPy `1.18.1`

## Task 1 — Why `burning_now` Had `F1 = 0.0050` at Default Threshold `0.50`
- **Prevalence & Probability Shift**: Fit set `[18, 30, 42]` has only **`5.22%`** active burning cells (vs **`9.79%`** in holdout `[54, 66]`).
- **Holdout `[54, 66]` Prob Distribution**: min=`0.0`, median=`0.0178`, p90=`0.2109`, p99=`0.3956`, max=`0.518`.
- **At `thr=0.50`**: Confusion matrix `TN=7390, FP=0, FN=800, TP=2` (`pred_pos=2` = `0.024%`), `Precision=1.0`, `Recall=0.0025`, `F1=0.005`, `ROC-AUC=0.8106`, **`PR-AUC=0.3046`**, `Brier=0.07919`, `ECE=0.03667`.
- **Strict Fit-CV Threshold Selection (Zero `[54,66]` Leakage)**: OOF CV over `[18, 30, 42]` selected **`thr = 0.2`**. Evaluated out-of-sample on `[54, 66]`: `TN=6799, FP=591, FN=522, TP=280`, `Precision=0.3215`, `Recall=0.3491`, **`F1=0.3347`**.

### Holdout `[54, 66]` Threshold Sweep (`burning_now`)
| Threshold | Pred Pos | TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 2431 | 576 | 1855 | 226 | 0.2369 | 0.7182 | 0.3563 |
| 0.10 | 1552 | 444 | 1108 | 358 | 0.2861 | 0.5536 | 0.3772 |
| 0.15 | 1120 | 343 | 777 | 459 | 0.3063 | 0.4277 | 0.3569 |
| 0.20 | 871 | 280 | 591 | 522 | 0.3215 | 0.3491 | 0.3347 |
| 0.25 | 657 | 235 | 422 | 567 | 0.3577 | 0.2930 | 0.3221 |
| 0.30 | 461 | 179 | 282 | 623 | 0.3883 | 0.2232 | 0.2835 |
| 0.35 | 234 | 96 | 138 | 706 | 0.4103 | 0.1197 | 0.1853 |
| 0.40 | 75 | 36 | 39 | 766 | 0.4800 | 0.0449 | 0.0821 |
| 0.45 | 11 | 7 | 4 | 795 | 0.6364 | 0.0087 | 0.0172 |
| 0.50 | 2 | 2 | 0 | 800 | 1.0000 | 0.0025 | 0.0050 |

## Task 2 — Temporal Causality Verification
- `CAL01` (`cutoff=30`, `11906` future/burst packets injected): all 31 features identical = **`True`**, all 4 outputs identical = **`True`**.
- `BLIND01` (`cutoff=30`, `11753` future/burst packets injected): all 31 features identical = **`True`**, all 4 outputs identical = **`True`**.

## Task 3 — Observed vs Unobserved & Synthetic Spatial Stress Patterns
| Slice | `n` | `ROC-AUC` | `PR-AUC` | `Brier` | `Precision` | `Recall` | `F1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Holdout `burning_now` (Observed) @ thr=0.20 | 1390 | 0.8588 | 0.3794 | 0.07002 | 0.3864 | 0.272 | 0.3192 |
| Holdout `burning_now` (Unobserved) @ thr=0.20 | 6802 | 0.8033 | 0.2907 | 0.08107 | 0.3142 | 0.3634 | 0.337 |
| Holdout `affected_now` (Observed) @ thr=0.50 | 1390 | 0.9352 | 0.9655 | 0.09801 | 0.9076 | 0.9342 | 0.9207 |
| Holdout `affected_now` (Unobserved) @ thr=0.50 | 6802 | 0.911 | 0.9155 | 0.13229 | 0.899 | 0.8009 | 0.8471 |

- **Isolated missing cells**: `est_burn=0.2206`, `est_aff=0.7249`, `obs_rel=0.0933`.
- **Large 12×12 contiguous blackout**: border missing `est_aff=0.7095` vs deep interior missing `est_aff=0.7276` *(honest limitation: spatial interpolation fades beyond ~5 cells from nearest sensor)*.
- **Entirely unobserved far zone**: `est_burn=0.0006`, `est_aff=0.001`, `obs_rel=0.0`, `state_unc=0.4514`.
- **Conflicting sensors (0.92 vs 0.12)**: `disagreement=0.5657`, `obs_rel=0.2195`.
- **Delayed packet (`av=34`)**: at `t=30` `est_burn=0.0004900000058114529` → at `t=34` `est_burn=0.004100000020116568`, `est_aff=0.6859599947929382`.

## Task 4 — Uncertainty Monotonicity & Calibration Audit
- **Coverage decrease** (`3 src → 1 src → 0 src+nbr → isolated`): passed=`True` (`{'3_src_age0': 0.045, '1_src_age0': 0.2783, '0_src_1nbr': 0.9867, '0_src_isolated': 1.0}`).
- **Disagreement increase** (`0 → mid → high`): passed=`True` (`{'std_0': 0.045, 'std_mid': 0.2488, 'std_high': 0.6702}`).
- **Age increase** (`0 → 2 → 4 steps`): passed=`True` (`{'age_0': 0.1617, 'age_2': 0.5211, 'age_4': 0.7265}`).
- **Empirical Error Alignment on Holdout `[54, 66]`**: Observed `obs_unc=0.6219` (`brier_burn=0.07002`, `brier_aff=0.09801`) vs Unobserved `obs_unc=0.9827` (`brier_burn=0.08107`, `brier_aff=0.13229`). Note: `observation_uncertainty` is a **monotonic heuristic reliability index**, not a calibrated probabilistic error bound.
