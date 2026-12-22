# FIRELINE — Stage 5: Physics-Based Fire Propagation & Hybrid Simulation Summary

Generated: `2026-12-22T07:48:49+00:00` | Python `3.12.10`, scikit-learn `1.9.0`, NumPy `2.5.3` | GPU required: `False`

## 1. Four-Mode Comparison on CAL01 Strict Holdout `[54, 66]` (`n = 8,192`)
Decision thresholds were selected strictly on CAL01 fit `[18, 30, 42]`. Holdout `[54, 66]` was evaluated only after architecture freeze.

| Target | Mode | Fit Thr | ROC-AUC | PR-AUC | Brier | LogLoss | IoU@Thr | F1 | Area AbsErr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `burning_now` | `physics_only` | 0.275 | 0.8698 | 0.3173 | 0.07589 | 0.23484 | 0.2761 | 0.4327 | 173.1 |
| `burning_now` | `ml_only` | 0.175 | 0.807 | 0.2827 | 0.08012 | 0.27441 | 0.1997 | 0.3329 | 270.51 |
| `burning_now` | `hybrid_physics_ml` | 0.275 | 0.8757 | 0.3372 | 0.07252 | 0.22646 | 0.2561 | 0.4078 | 23.42 |
| `burning_now` | `sensor_assimilated_hybrid` | 0.275 | 0.8775 | 0.3434 | 0.07217 | 0.2254 | 0.261 | 0.4139 | 29.84 |
| `affected_now` | `physics_only` | 0.525 | 0.9699 | 0.9788 | 0.06894 | 0.22418 | 0.8617 | 0.9257 | 333.71 |
| `affected_now` | `ml_only` | 0.35 | 0.8981 | 0.904 | 0.14165 | 0.47359 | 0.7691 | 0.8695 | 1234.7 |
| `affected_now` | `hybrid_physics_ml` | 0.5 | 0.9711 | 0.9796 | 0.06511 | 0.21369 | 0.867 | 0.9288 | 210.65 |
| `affected_now` | `sensor_assimilated_hybrid` | 0.5 | 0.9711 | 0.9795 | 0.06532 | 0.21432 | 0.8666 | 0.9286 | 226.93 |
| `new_affected_3` | `physics_only` | 0.15 | 0.8301 | 0.1614 | 0.05096 | 0.18921 | 0.1206 | 0.2152 | 99.88 |
| `new_affected_3` | `ml_only` | 0.125 | 0.7701 | 0.1574 | 0.05134 | 0.19652 | 0.0954 | 0.1742 | 103.2 |
| `new_affected_3` | `hybrid_physics_ml` | 0.125 | 0.8412 | 0.1724 | 0.05048 | 0.18736 | 0.1235 | 0.2199 | 187.37 |
| `new_affected_3` | `sensor_assimilated_hybrid` | 0.125 | 0.838 | 0.1687 | 0.05065 | 0.18975 | 0.1246 | 0.2217 | 177.97 |
| `new_affected_6` | `physics_only` | 0.225 | 0.8617 | 0.3074 | 0.07844 | 0.2498 | 0.2485 | 0.398 | 138.3 |
| `new_affected_6` | `ml_only` | 0.225 | 0.7965 | 0.3013 | 0.08136 | 0.27832 | 0.1931 | 0.3236 | 106.21 |
| `new_affected_6` | `hybrid_physics_ml` | 0.2 | 0.8742 | 0.3379 | 0.07693 | 0.24495 | 0.2614 | 0.4145 | 272.88 |
| `new_affected_6` | `sensor_assimilated_hybrid` | 0.2 | 0.8697 | 0.3338 | 0.07721 | 0.24815 | 0.247 | 0.3962 | 261.15 |

## 2. BLIND01 & BLIND02 Unsupervised Causal Summary (No Accuracy Claims)
| Scenario | Mode | t=30 Expected Burned (ha) | t=30 New 60m (cells) | t=66 Expected Burned (ha) | t=66 Monotonic Consistency |
|---|---|---:|---:|---:|---|
| `BLIND01` | `physics_only` | 621.68 | 301.36 | 3086.09 | True |
| `BLIND01` | `ml_only` | 318.71 | 253.86 | 2054.99 | True |
| `BLIND01` | `hybrid_physics_ml` | 558.5 | 209.69 | 3007.68 | True |
| `BLIND01` | `sensor_assimilated_hybrid` | 571.37 | 215.37 | 3019.23 | True |
| `BLIND02` | `physics_only` | 634.44 | 309.8 | 3150.74 | True |
| `BLIND02` | `ml_only` | 559.54 | 257.46 | 2072.19 | True |
| `BLIND02` | `hybrid_physics_ml` | 613.95 | 212.84 | 3058.16 | True |
| `BLIND02` | `sensor_assimilated_hybrid` | 617.57 | 219.53 | 3072.46 | True |

## 3. Six-Unit Containment Integration (`intervention_step_18` Mid-Fire Causal)
| Scenario | Strategy | Burned Area (ha) | Containment (min) | Unit Travel (km) | Saved vs None (ha) | Saved/km |
|---|---|---:|---:|---:|---:|---:|
| `CAL01` | `none` | 3519 | 720 | 0.0 | 0 | 0.0 |
| `CAL01` | `greedy` | 2265 | 720 | 56.3 | 1254 | 22.27 |
| `CAL01` | `optimised_mas_baseline` | 1465 | 720 | 77.79 | 2054 | 26.4 |
| `CAL01` | `physics_only_mas` | 2414 | 720 | 65.79 | 1105 | 16.8 |
| `CAL01` | `hybrid_physics_ml_mas` | 2528 | 720 | 53.17 | 991 | 18.64 |
| `CAL01` | `sensor_assimilated_hybrid_mas` | 2879 | 720 | 53.57 | 640 | 11.95 |
| `BLIND01` | `none` | 3468 | 720 | 0.0 | 0 | 0.0 |
| `BLIND01` | `greedy` | 2990 | 720 | 51.94 | 478 | 9.2 |
| `BLIND01` | `optimised_mas_baseline` | 2661 | 720 | 50.27 | 807 | 16.05 |
| `BLIND01` | `physics_only_mas` | 2565 | 720 | 51.09 | 903 | 17.67 |
| `BLIND01` | `hybrid_physics_ml_mas` | 2450 | 720 | 55.81 | 1018 | 18.24 |
| `BLIND01` | `sensor_assimilated_hybrid_mas` | 2222 | 720 | 64.44 | 1246 | 19.34 |
| `BLIND02` | `none` | 3507 | 720 | 0.0 | 0 | 0.0 |
| `BLIND02` | `greedy` | 2977 | 720 | 51.78 | 530 | 10.24 |
| `BLIND02` | `optimised_mas_baseline` | 2468 | 720 | 62.2 | 1039 | 16.7 |
| `BLIND02` | `physics_only_mas` | 2789 | 720 | 54.66 | 718 | 13.14 |
| `BLIND02` | `hybrid_physics_ml_mas` | 2786 | 720 | 54.68 | 721 | 13.19 |
| `BLIND02` | `sensor_assimilated_hybrid_mas` | 2600 | 720 | 53.61 | 907 | 16.92 |

## 4. REDTEAM 15-Experiment Suite & Runtime
- REDTEAM Experiments Passed: **15 / 15** (`all_passed=True`)
- Single CA Step: **0.3499 ms**
- Full 100-Step Trajectory (Physics vs Hybrid): **122.42 ms** vs **152.56 ms**
- Checkpoint t=30 + 60m (`n_ensemble=36`) Mode D runtime: **4379.52 ms**, peak `tracemalloc`: **11.485 MB**

## Reproduce
```powershell
python fireline_system/simulation/physics_audit.py
python fireline_system/simulation/hybrid_engine.py
python fireline_system/simulation/redteam.py
python fireline_system/simulation/evaluate.py
python fireline_system/tests/test_stage5_hybrid_simulation.py
```
