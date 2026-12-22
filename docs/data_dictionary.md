# FIRELINE & THE BLACKOUT — Data Dictionary

## 1. Official Input Datasets (`data/blackout/`)

All 10 official CSV files are preserved byte-for-byte immutable (verified via SHA-256 in `reports/stage4_dataset_and_feature_audit.json` and `tests/test_stage02_audit.py`).

| File | Location | Role | Key Cleaning Notes |
|---|---|---|---|
| `terrain.csv` | `data/blackout/core_reference/` | `64×64` elevation, fuel density, fuel moisture, land cover | `4,186 → 4,096` unique cells (`90` exact dups removed); `186` `ft→m`; `71` `-999` fuel sentinels; `134` missing moisture; `206` non-burnable rock cells |
| `weather.csv` | `data/blackout/core_reference/` | Reference weather observations | Unit conversion & bounds validation |
| `historical_transitions.csv` | `data/blackout/core_reference/` | One-step ignition examples (`120` scenarios) | `12,120 → 12,000` dedup rows (`120` exact dups removed); `scenario_id` excluded from features |
| `resources.csv` | `data/blackout/core_reference/` | 6 immutable firefighting units `U1..U6` | Speed (`60–100 m/min`), capacity (`6–14 cells`), cooldown (`25–50 min`), start cells (`C0000`, `C0063`, `C4032`, `C4095`, `C0032`, `C2048`) |
| `scenario_catalog.csv` | `data/blackout/` | `CAL01`, `BLIND01`, `BLIND02` metadata & ignition `C2015` | Official ignition cell `C2015 = (31, 31)` |
| `sensor_sources.csv` | `data/blackout/` | `DRONE_A`, `DRONE_B`, `SAT_A`, `GROUND_A` metadata | Used for source-level reliability context |
| `checkpoints.csv` | `data/blackout/` | Forecast checkpoints (`18, 30, 42, 54, 66`) | `10 min` per step (`180–660 min`) |
| `calibration_truth.csv` | `data/blackout/` | `CAL01` labels (`20,480` = `5 × 4,096`) | `[18, 30, 42]` fit only; `[54, 66]` strictly held out |
| `thermal_packets.csv` | `data/blackout/` | Delayed/noisy thermal observations (`60,533` rows) | `1,354` exact dups removed; `pct→fraction`; `-999` & outlier rejection; filtered by `available_step <= cutoff_step` & `event_step <= cutoff_step` |
| `weather_packets.csv` | `data/blackout/` | Delayed weather observations (`4,087` rows) | `171` exact dups removed; `km/h→m/s`; invalid wind directions rejected |

## 2. Exported Stage 8 Prediction CSVs

- `data/blackout/stage8_blackout_blind_predictions.csv` — `40,960` rows (`2 blind scenarios × 5 checkpoints × 4,096 cells`).
- `data/blackout/stage8_blackout_cal01_predictions.csv` — `20,480` rows (`CAL01 × 5 checkpoints × 4,096 cells`).

Columns:
- `scenario_id`, `cutoff_step`, `cell_id` — unique composite key (`0` duplicates).
- `p_burning_now` — probability cell is actively burning at `cutoff_step` (`[0, 1]`).
- `p_affected_now` — probability cell is cumulatively affected at `cutoff_step` (`[0, 1]`).
- `p_new_affected_30m` — probability cell newly becomes affected in next 3 steps (`30 min`).
- `p_new_affected_60m` — probability cell newly becomes affected in next 6 steps (`60 min`, `>= p_new_affected_30m`).
- `state_uncertainty` — bounded state uncertainty indicator (`[0, 1]`).
- `obs_reliability` — causal sensor reliability score (`[0, 1]`).
