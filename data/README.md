# Data Directory Guide

- **`blackout/` (Official Immutable Inputs)** — The 10 official competition CSV datasets (`terrain.csv`, `weather.csv`, `historical_transitions.csv`, `resources.csv`, `scenario_catalog.csv`, `sensor_sources.csv`, `checkpoints.csv`, `calibration_truth.csv`, `thermal_packets.csv`, `weather_packets.csv`). Never edit these files.
- **`blackout/processed/` (Generated Clean Artifacts)** — Deduplicated, unit-converted CSVs and `.npy` spatial grids produced by `core/blackout_pipeline.py`.
- **`blackout/stage8_blackout_*.csv` & `blackout_predictions_*.csv` (Generated Outputs)** — Exported checkpoint predictions (`40,960` blind rows, `20,480` CAL01 rows).
- **`raw/` & `processed/`** — Weather/DEM assets for the standalone interactive Engine A (`core/sim.py`).
- **`fireline.db` (Runtime SQLite Database)** — WAL-mode persistence for user Ember runs (`origin_tag='user_run'` only), `blackout_runs`, `stage4_runs`, `stage5_runs`, `stage6_7_runs`, and `audit_log`.
