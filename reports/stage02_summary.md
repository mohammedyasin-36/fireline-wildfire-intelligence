# FIRELINE Stage 02 — Official Dataset Engineering Audit Summary

Generated (UTC): `2026-12-22T12:58:48+00:00`

## 1. Executive Classification of Findings

| Finding | Classification | Evidence / Detail |
|---|---|---|
| Extracted CSVs match ZIP SHA-256 (`10/10` files) | **Verified by executed test** | `reports/dataset_inventory.csv` (`zip_hash_match=True` for all 10 files) |
| `64x64` grid (`4,096` cells, `x_m`/`y_m`, `206` rock = `burnable==0`) | **Verified by executed test** | `reports/spatial_integrity_report.json` |
| Packet filtering enforces `available_step <= cutoff` & `event_step <= cutoff` | **Verified by source inspection & executed test** | Wind invariant: `True`, Pred invariant: `True`, Delayed blocked/enabled: `True/True` |
| `BLIND01`/`BLIND02` ground truth absent from `calibration_truth.csv` & tuning | **Verified by source inspection & executed test** | `calibration_truth.csv` scenarios = `['CAL01']` only |
| Intra-`CAL01` calibration & tuning split (`[18,30,42]` fit vs `[54,66]` holdout) | **Verified by source inspection & executed test** | `core/blackout_pipeline.py` holds out `[54,66]` from both sensor & hyperparameter fit. |
| `historical_transitions.csv` `120` dups removed & `GroupKFold(scenario_id)` CV | **Verified by source inspection & executed test** | Raw: `2386/12120` (`0.196865`) vs Dedup: `2360/12000` (`0.196667`). |
| `clean_thermal_packets()` enforces strict `[0.0, 1.0]` normalized range | **Verified by source inspection & executed test** | Values `< 0.0` or `> 1.0` rejected cleanly. |
| `core_reference/weather.csv` (`1,571` rows, `35` dups, `815` km/h, `75` NaNs) is unused by `blackout_pipeline.py` | **Verified by source inspection** | Audited completely in Stage 02; packet pipeline relies on time-indexed `weather_packets.csv`. |
| Separate fit (`[18,30,42]`) vs holdout (`[54,66]`) calibration, deduplicated transitions test, and thermal `>1.0` physical check | **Proposed future remediation** | Deferred cleanly to Stage 03+ upon explicit approval. |

## 2. Dataset Quality & Row-Level Provenance Summary
- Full row-level audit trail written to `reports/row_provenance_audit.csv` (`39086` documented non-pass-through events with `source_row_idx`, `record_id`, `action`, `rule_id`).
- **`terrain.csv`**: `4186` raw → `4096` clean (`90` exact dups, `0` conflicting dups, `186` `ft→m`, `71` `-999` fuel, `134` moisture NaNs).
- **`weather.csv`**: `1571` raw → `1536` unique (`35` exact dups, `0` conflicts, `815` `km/h→m/s`, `75` speed NaNs).
- **`historical_transitions.csv`**: `12120` raw (`120` exact dups → `12000` unique; `303` moisture NaNs).
- **`thermal_packets.csv`**: `60533` raw → `59179` unique (`1354` exact dups, `0` packet_id conflicts) → `54167` valid retained (`1923` NaN, `2049` `-999`, `356` negative artifacts, `684` `>1.0` saturation). `329` valid multi-sensor conflicts (`diff > 0.35`) retained & weighted.
- **`weather_packets.csv`**: `4087` raw → `3916` unique (`171` exact dups, `0` packet_id conflicts) → `3255` valid wind vector rows.

## 3. Spatial & Temporal Integrity Highlights
- **Spatial**: `4096` cells (`C0000..C4095`), exact `x_m`/`y_m` geometry (`True/True`), `206` rock cells match `calibration_truth.burnable == 0` (`True`).
- **Temporal**: Delayed packets (`available_step > event_step`): `77.21%` thermal (max `12` steps), `68.13%` weather (max `12` steps). `0` `available_step < event_step` violations. Raw packet CSVs are unsorted on disk (`is_monotonic_increasing=False`).

## 4. Verification Status & Remaining Operational Notes
1. Strict `CAL01` holdout (`[18,30,42]` fit vs `[54,66]` holdout) implemented & verified in `core/blackout_pipeline.py`.
2. `historical_transitions.csv` deduplicated (`12,000` unique rows) & evaluated under `GroupKFold(scenario_id)`.
3. `clean_thermal_packets()` enforces strict `[0.0, 1.0]` normalized range.
4. Remaining limitation: `BLIND01`/`BLIND02` have no ground truth labels in the official ZIP (`Synthetic benchmark only`).
