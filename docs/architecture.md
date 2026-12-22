# FIRELINE & THE BLACKOUT — Architecture

## 1. Canonical Repository Structure

This repository preserves the authoritative package layout required by existing trained `.joblib` artifacts (for example, `models/predictive/*.joblib` stores references to `predictive.engine`), frozen reports, and test suites:

- **SOURCE**
  - `config.py`, `config.yaml` — centralised grid, weather, runtime, and frozen benchmark configuration.
  - `core/` — shared infrastructure: `blackout_pipeline.py`, `blackout_audit.py`, `db.py` (SQLite WAL), `preprocess.py`, `schema_adapter.py`, `train_models.py`, `sim.py` (**Engine A**), `perception.py`, `agents.py`.
  - `state_estimation/` — causal multi-source sensor fusion (`sensor_fusion.py`), reliability/uncertainty (`reliability.py`), hidden-state classifier (`state_estimator.py`), and red-team validation (`redteam_validation.py`).
  - `predictive/` — `transition_model.py` (`GroupKFold-5`), `features.py` (55 causal features), `engine.py` (4-target `PredictiveEngine`), `evaluate.py`, `integration.py`.
  - `simulation/` — **Engine B**: `hybrid_engine.py` (Modes A/B/C/D), `physics_audit.py`, `redteam.py`, `evaluate.py`, `blackout_stage8.py`, `stage10_verification.py`.
  - `containment/` — `mas_engine.py` (6 immutable units `U1..U6`, terrain A*, `Priority_j`), `optimiser.py` (`linear_sum_assignment` minimising `J = w1*A + w2*T + w3*R + w4*D`).
  - `api/` — `server.py` (FastAPI + WebSocket `/ws/sim` + optional `X-API-Key` auth) and `benchmark.py`.
  - `ui/` — `index.html` (offline zero-CDN WebGL 3D dashboard).
  - `scripts/` — `run.py` (unified CLI entrypoint) and `fetch_real_data.py` (optional online fetcher).
- **INPUT DATA** — `data/blackout/` (10 official competition CSVs; immutable) and `data/raw/`.
- **MODEL ARTEFACTS** — `models/` (trained `.joblib` models + metadata + frozen `stage5_hybrid_config.json`).
- **GENERATED OUTPUTS** — `data/blackout/processed/`, `data/processed/`, `data/blackout/*predictions*.csv`, `data/fireline.db`.
- **TEST EVIDENCE** — `tests/` (9 automated suites) and `reports/` (JSON/CSV/MD evaluation reports).
- **DOCUMENTATION** — `README.md`, `docs/` (`architecture.md`, `data_dictionary.md`, `limitations.md`, plus official PDFs/ZIPs), `data/README.md`, `models/README.md`.

## 2. Two Clearly Separated Simulation Engines

| Engine | Modules | Terrain & Ignition | Purpose |
|---|---|---|---|
| **Engine A (Interactive)** | `core/sim.py`, `core/agents.py`, `core/perception.py` | Synthetic Nilgiris DEM fallback; default `(34, 24)` / user pins | Interactive `Ember Spread Model` & `Live Containment` UI |
| **Engine B (Official Benchmark)** | `simulation/hybrid_engine.py`, `core/blackout_pipeline.py`, `simulation/blackout_stage8.py` | 10 official CSVs; `C2015 = (31, 31)` | Official `THE BLACKOUT` checkpoints & 6-unit containment benchmarks |

## 3. Data & Inference Flow

```mermaid
flowchart LR
  CSV["10 Official CSVs (data/blackout/)"] --> P2["core/blackout_pipeline.py\n(dedup, unit conversion, causal filter)"]
  P2 --> SE["state_estimation/\n(sensor fusion, reliability, state estimator)"]
  SE --> PR["predictive/\n(4 targets: burning, affected, +30m, +60m)"]
  P2 --> SIM["simulation/hybrid_engine.py\n(Modes A/B/C/D, n_ensemble=36)"]
  PR --> SIM
  SIM --> MAS["containment/\n(U1..U6, A*, Nearest / Greedy / Hungarian)"]
  SIM --> S8["simulation/blackout_stage8.py\n(40,960 blind + 20,480 CAL01 CSVs)"]
  S8 --> S10["simulation/stage10_verification.py\n(15 checks + Stage 8 direct eval)"]
  SIM --> API["api/server.py + core/db.py"]
  MAS --> API
  API --> UI["ui/index.html (Offline WebGL 3D)"]
```

## 4. Key Architectural Rules

- **Strict causality**: every checkpoint filters `available_step <= cutoff_step` and `event_step <= cutoff_step`.
- **Holdout isolation**: `CAL01` `[18, 30, 42]` for fit/threshold selection; `[54, 66]` strictly held out for evaluation.
- **No seed/demo data in production DB**: `EngineState.__init__()` purges any non-`user_run` rows; `FirelineDB.save_ember_run()` accepts only `origin_tag='user_run'`.
- **Zero circular dependencies**: verified across all Python modules via AST import audit.
