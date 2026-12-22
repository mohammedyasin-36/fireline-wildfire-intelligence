# FIRELINE — Wildfire Simulation, Forecasting & Containment Platform

**OOTY HACKS 2026 — PS1 (`PS1_1.pdf`) & Bonus Challenge: THE BLACKOUT (`PS1_THE_BLACKOUT_Participant_Release.pdf`)**

An offline-first, CPU-capable decision-support platform built on a **64 × 64 grid (100 m/cell, 4,096 ha, 10-minute step interval)** combining:
- Official dataset validation, deduplication, unit normalisation, and causal packet filtering.
- Multi-source sensor fusion (`DRONE_A`, `DRONE_B`, `SAT_A`, `GROUND_A`), disagreement detection, and reliability/uncertainty estimation.
- Predictive AI for active burning, cumulative affected state, and 30-/60-minute new spread forecasting.
- Physics-informed, semi-empirical wildfire propagation (4 independently selectable modes: `physics_only`, `ml_only`, `hybrid_physics_ml`, `sensor_assimilated_hybrid`).
- Six-unit firefighting dispatch (`U1..U6`) with immutable official speed, capacity, and cooldown constraints and terrain-aware A\* routing.
- FastAPI backend, SQLite WAL persistence, optional `X-API-Key` authentication, and a zero-CDN WebGL 3D interface.

---

## 1. Official Problem Contract

| Parameter | Specification |
|---|---|
| Spatial grid | `64 × 64` = `4,096` cells (`3,890` burnable, `206` non-burnable rock) |
| Resolution | `100 m × 100 m` (`1 ha` per cell, `40.96 km²` total) |
| Time step | `10 minutes` per simulation tick |
| Official ignition | `C2015` = `(row 31, col 31)` |
| Firefighting units | `U1..U6` loaded strictly from `data/blackout/core_reference/resources.csv` |
| BLACKOUT checkpoints | `18, 30, 42, 54, 66` (`CAL01` fit `[18, 30, 42]`, holdout `[54, 66]`; `BLIND01`/`BLIND02` unlabeled) |
| Strict causality | `available_step <= cutoff_step` **and** `event_step <= cutoff_step` |
| Connectivity | Core simulation and inference run **100% offline on CPU** |

---

## 2. Repository Structure

| Path | Responsibility |
|---|---|
| `config.py`, `config.yaml` | Centralised grid, weather, runtime, and frozen benchmark configuration |
| `core/` | Official dataset cleaning & audit (`blackout_pipeline.py`, `blackout_audit.py`), SQLite WAL store (`db.py`), terrain preprocessing (`preprocess.py`), interactive Engine A (`sim.py`, `agents.py`, `perception.py`) |
| `state_estimation/` | Causal sensor fusion, disagreement & reliability scoring, RF hidden-state estimator |
| `predictive/` | `GroupKFold-5` one-step transition learner + 4-target causal `PredictiveEngine` (`burning_now`, `affected_now`, `new_affected_3`, `new_affected_6`) |
| `simulation/` | Official Engine B (`hybrid_engine.py`), physics audit, 15-experiment red-team suite, Stage 8 BLACKOUT exporter, Stage 10 verification checks |
| `containment/` | Six-unit state machine & terrain A\* (`mas_engine.py`), multi-objective Hungarian optimiser (`optimiser.py`) |
| `api/` | FastAPI + WebSocket `/ws/sim` backend (`server.py`) & identical-seed benchmark (`benchmark.py`) |
| `ui/` | Offline zero-CDN WebGL 3D interface (`index.html`) |
| `scripts/` | Unified CLI runner (`run.py`) & optional online weather/DEM fetcher (`fetch_real_data.py`) |
| `tests/` | 9 automated verification suites (unit, integration, validation, security, regression) |
| `data/` | Immutable official CSVs (`data/blackout/`), cleaned artifacts, exported prediction CSVs |
| `models/` | Trained `.joblib` artifacts & frozen coupling config (requires Python `3.12.10`, `scikit-learn==1.9.0`) |
| `reports/` | Generated JSON/CSV/MD data-quality, calibration, holdout, red-team & benchmark reports |
| `docs/` | [Architecture](docs/architecture.md), [Data Dictionary](docs/data_dictionary.md), [Limitations](docs/limitations.md) & official PDFs |

---

## 3. Architecture & Data Flow

```mermaid
flowchart LR
  CSV["10 Official CSVs"] --> P["core/blackout_pipeline.py\n(dedup, units, causal filter)"]
  P --> SE["state_estimation/\n(fusion, reliability, state)"]
  SE --> PR["predictive/\n(4 targets: burn, aff, +30m, +60m)"]
  P --> SIM["simulation/hybrid_engine.py\n(Modes A/B/C/D, n=36)"]
  PR --> SIM
  SIM --> MAS["containment/\n(U1..U6, A*, Nearest / Greedy / Hungarian)"]
  SIM --> S8["simulation/blackout_stage8.py\n(40,960 blind + 20,480 CAL01 CSVs)"]
  SIM --> API["api/server.py + core/db.py"]
  MAS --> API
  API --> UI["ui/index.html (Offline WebGL 3D)"]
```

- **Engine A (`core/sim.py`)**: Interactive semi-empirical simulator (`Ember Spread Model` & `Live Containment`) loading the official PS1 `terrain.csv` DEM (`OFFICIAL_PS1_TERRAIN`).
- **Engine B (`simulation/hybrid_engine.py` + `core/blackout_pipeline.py`)**: Official `C2015` `THE BLACKOUT` checkpoint and six-unit containment engine.

---

## 4. Quick Start (Verified Offline Stack)

> **Compatibility**: All `.joblib` tree models were trained with **Python `3.12.10`**, **`scikit-learn==1.9.0`**, and **`numpy==2.5.3`**. Always run from the `fireline_system/` package root so pickled module paths (`predictive.engine`) resolve cleanly.

```powershell
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. (Optional) Enable API-key authentication on mutating endpoints
$env:FIRELINE_API_KEY = "your-strong-random-key"

# 3. Start backend + WebGL 3D UI at http://127.0.0.1:8000
python scripts/run.py --mode server

# 4. Run Stage 10 verification checks (15/15) & direct Stage 8 CSV evaluation
python scripts/run.py --mode verify

# 5. Regenerate Stage 8 blind (40,960 rows) & CAL01 (20,480 rows) prediction CSVs
python scripts/run.py --mode blackout

# 6. Run all 9 automated test suites
python scripts/run.py --mode tests
```

---

## 5. Key Verified Results

### BLACKOUT Export Evaluation (`CAL01` Strict Holdout `[54, 66]`, `n = 8,192`, `n_ensemble = 36`, fit-only thresholds)

Direct evaluation of `data/blackout/stage8_blackout_cal01_predictions.csv`:

| Target | Fit Thr | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `burning_now` | 0.275 | 0.8775 | 0.3434 | 0.3544 | 0.4975 | 0.4139 | 0.07217 |
| `affected_now` | 0.500 | 0.9711 | 0.9795 | 0.8942 | 0.9657 | 0.9286 | 0.06532 |
| `new_affected_3` (+30m) | 0.125 | 0.8380 | 0.1687 | 0.1817 | 0.2842 | 0.2217 | 0.05065 |
| `new_affected_6` (+60m) | 0.200 | 0.8697 | 0.3338 | 0.3560 | 0.4465 | 0.3962 | 0.07721 |

### Six-Unit Containment (`t = 18` Mid-Fire Dispatch, 720-min Horizon)

| Obs Mode | Scenario | None (ha) | Nearest (ha) | Hungarian (ha) | ΔArea (ha) | Nearest (km) | Hungarian (km) | Contained |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `full_obs_t18` | `CAL01` | 3,519 | 1,890 | 2,529 | +639 | 77.426 | 84.082 | False |
| `full_obs_t18` | `BLIND01` | 3,468 | 2,918 | 2,096 | -822 | 51.369 | 98.578 | False |
| `full_obs_t18` | `BLIND02` | 3,507 | 2,566 | 2,122 | -444 | 66.322 | 99.095 | False |
| `blackout_partial_obs_t18` | `CAL01` | 3,519 | 3,334 | 3,295 | -39 | 73.114 | 96.064 | False |
| `blackout_partial_obs_t18` | `BLIND01` | 3,468 | 2,793 | 3,121 | +328 | 75.612 | 93.508 | False |
| `blackout_partial_obs_t18` | `BLIND02` | 3,507 | 3,231 | 3,406 | +175 | 66.358 | 100.299 | False |

- `hungarian_optimised` beats `none` on **6/6** comparisons, beats `baseline_nearest` on burned area in **3/6** comparisons (`2/3` full-obs, `1/3` partial-obs), beats `baseline_nearest` on Objective `J` in **2/6** comparisons, and travels farther on **6/6**.

---

## 6. Security & Data Integrity

- **Optional API-key auth**: Set `FIRELINE_API_KEY` to enforce constant-time `X-API-Key` validation (`HTTP 401`) on mutating and persistence endpoints.
- **Upload hardening**: Path-traversal rejection, strict extension allowlist (`.csv`, `.json`, `.parquet`), `10 MB` size cap, and atomic model rollback on failed retrain.
- **Strict data separation**: Automated tests isolate SQLite mutations inside temporary databases; zero `seed_demo` rows are allowed in production (`FirelineDB.save_ember_run()` accepts `origin_tag='user_run'` only).
- **Zero external CDNs**: The UI loads and runs offline without third-party scripts or fonts.
- **No secrets committed**: `.env`, keys, local `.venv`, runtime `data/fireline.db`, and backups are excluded via `.gitignore`.

---

## 7. Known Limitations

See [docs/limitations.md](docs/limitations.md) for full details:
1. Both physics engines are semi-empirical approximations, not field-validated Rothermel simulators.
2. `BLIND01`/`BLIND02` ground truth labels are absent from the official ZIP; zero blind accuracy is claimed.
3. `new_affected_3` (30-min rare event) carries a notable precision/recall trade-off (`PR-AUC = 0.1687`).
4. Mid-fire `t=18` strategies reduce burned area without achieving full containment (`contained=False`) inside 720 minutes.
5. `capacity_cells` and `cooldown_min` tactical reach/reset mechanics are explicit simulation assumptions.
6. `/api/ember/viirs` produces offline physics-simulated hotspots (no live NASA FIRMS API key configured).

---

## 8. Documentation Index

- [Architecture & Data Flow](docs/architecture.md)
- [Data Dictionary](docs/data_dictionary.md) · [data/README.md](data/README.md)
- [Model Inventory](models/README.md)
- [Limitations & Assumptions](docs/limitations.md)
- [Stage 10 Evaluation Report](reports/stage10_final_evaluation_report.md)
