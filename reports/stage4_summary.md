# FIRELINE — Stage 4: Predictive AI Engine Summary

Generated: `2026-12-21T17:20:10+00:00` | Runtime: `120.54s` | Python `3.12.10`, scikit-learn `1.9.0`, NumPy `2.5.3`

## Model B — One-Step Spread Transition (`historical_transitions.csv`, 12,000 dedup / 120 scenarios GroupKFold-5)
| Candidate | ROC-AUC | PR-AUC | Brier | LogLoss | ECE | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Simple Heuristic Baseline | 0.7453 | 0.4367 | 0.14007 | 0.46356 | 0.05365 | 0.4562 |
| Logistic Regression (uncalibrated) | 0.8322 | 0.5761 | 0.11645 | 0.37092 | 0.00713 | 0.5589 |
| Random Forest (isotonic) | 0.8256 | 0.5613 | 0.11819 | 0.37867 | 0.00328 | 0.5521 |

## Model A — CAL01 Strict Holdout `[54, 66]` Fair Comparison (`n = 8,192`)
| Target | Model / Baseline | Thr | ROC-AUC | PR-AUC | Brier | LogLoss | ECE | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `burning_now` | Persistence Baseline | 0.325 | 0.5017 | 0.1195 | 0.10673 | 1.24257 | 0.11837 | 0.1155 |
| `burning_now` | Physics-Only Baseline | 0.3 | 0.8698 | 0.3212 | 0.07551 | 0.23269 | 0.0223 | 0.4056 |
| `burning_now` | LR (sigmoid) | 0.175 | 0.807 | 0.2827 | 0.08012 | 0.27441 | 0.03463 | 0.3329 |
| `burning_now` | RF (sigmoid) | 0.225 | 0.8104 | 0.2789 | 0.08061 | 0.27544 | 0.03786 | 0.1703 |
| `burning_now` | Selected Stage 4 Engine | 0.175 | 0.807 | 0.2827 | 0.08012 | 0.27441 | 0.03463 | 0.3329 |
| `affected_now` | Persistence Baseline | 0.325 | 0.7224 | 0.7838 | 0.30125 | 2.1341 | 0.28852 | 0.6666 |
| `affected_now` | Physics-Only Baseline | 0.525 | 0.9701 | 0.9789 | 0.06664 | 0.21856 | 0.0251 | 0.9277 |
| `affected_now` | LR (sigmoid) | 0.225 | 0.9051 | 0.9274 | 0.12741 | 0.40197 | 0.09419 | 0.8738 |
| `affected_now` | RF (sigmoid) | 0.5 | 0.904 | 0.9061 | 0.1428 | 0.49715 | 0.15913 | 0.8587 |
| `affected_now` | Selected Stage 4 Engine | 0.5 | 0.8981 | 0.904 | 0.14165 | 0.47359 | 0.1525 | 0.8588 |
| `new_affected_3` | Persistence Baseline | 0.125 | 0.5303 | 0.068 | 0.05822 | 0.42669 | 0.04502 | 0.1017 |
| `new_affected_3` | Physics-Only Baseline | 0.1 | 0.8349 | 0.1748 | 0.05037 | 0.1837 | 0.02246 | 0.2641 |
| `new_affected_3` | LR (sigmoid) | 0.15 | 0.7845 | 0.1572 | 0.05241 | 0.20154 | 0.02282 | 0.0 |
| `new_affected_3` | RF (sigmoid) | 0.05 | 0.7703 | 0.1575 | 0.05134 | 0.19649 | 0.01262 | 0.2207 |
| `new_affected_3` | Selected Stage 4 Engine | 0.05 | 0.7701 | 0.1574 | 0.05134 | 0.19652 | 0.01265 | 0.2211 |
| `new_affected_6` | Persistence Baseline | 0.225 | 0.5689 | 0.1261 | 0.10097 | 0.45528 | 0.07768 | 0.1691 |
| `new_affected_6` | Physics-Only Baseline | 0.225 | 0.8652 | 0.3361 | 0.07635 | 0.24254 | 0.02576 | 0.3816 |
| `new_affected_6` | LR (sigmoid) | 0.1 | 0.804 | 0.2889 | 0.08533 | 0.29016 | 0.03238 | 0.3618 |
| `new_affected_6` | RF (sigmoid) | 0.1 | 0.7971 | 0.3014 | 0.08135 | 0.27818 | 0.01439 | 0.3421 |
| `new_affected_6` | Selected Stage 4 Engine | 0.1 | 0.7965 | 0.3013 | 0.08136 | 0.27832 | 0.01437 | 0.3422 |

## Red-Team Verification Gates
- Causal Future-Packet Invariance (`CAL01 t=18,30`, `BLIND01 t=30,54`): **True**
- Missing Observation Region (`12x12` border affected=0.8452, far burn=0.00962): **True**
- Delayed Packet Gate (`av=34`): **True**
- Contradictory Sensors (`DRONE_A=0.92 vs DRONE_B=0.10`): **True**
- Sudden Wind Shift Rotation (`270 vs 90 deg`): **True**
- Moisture Sensitivity (`0.08 vs 0.75`): **True**
- Non-Burnable Rock = 0 (`max=0.0`): **True**
- Frontier > Burned Interior & `new6 >= new3`: **True**

## Reproduce
```powershell
python fireline_system/predictive/evaluate.py
python fireline_system/tests/test_stage4_predictive_engine.py
```
