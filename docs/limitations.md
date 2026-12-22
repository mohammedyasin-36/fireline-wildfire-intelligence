# FIRELINE & THE BLACKOUT — Honest Technical Limitations & Assumptions

1. **Physics Qualification (Not Empirically Validated)**
   - Both **Engine A** (`core/sim.py`, heuristic constants `0.23, 2.3, 0.055, 0.115`) and **Engine B** (`simulation/hybrid_engine.py`, logistic transition fit on `historical_transitions.csv` + `CAL01 [18, 30, 42]` scaling) are **physics-informed, semi-empirical simulation approximations**, not field-validated Rothermel wildfire simulators.
2. **Engine A Terrain & Hotspot Fallbacks**
   - In `core/preprocess.py`, when no external GeoTIFF DEM is supplied, `Engine A` uses a synthetic Nilgiris DEM fallback (`main_terrain_origin: "SYNTHETIC"` in `/api/health`).
   - `/api/ember/viirs` generates deterministic offline physics-simulated hotspots (`is_live_satellite: false`); no live NASA FIRMS API key is configured.
3. **30-Minute Rare-Event Forecast Trade-Off (`new_affected_3`)**
   - On `CAL01` holdout `[54, 66]`, `new_affected_3` has `5.71%` prevalence, `ROC-AUC = 0.8380`, `PR-AUC = 0.1687`, `Precision = 0.1817`, `Recall = 0.2842`, `F1 = 0.2217` (at fit-only threshold `0.125`).
   - Treat `new_affected_3` as probabilistic decision support, not dependable cell-level fire detection.
4. **Containment Not Achieved Within 720 Minutes**
   - For mid-fire `t=18` dispatch, all evaluated intervention strategies reduce burned area relative to `none`, but **`contained=False`** at the `720-minute` evaluation limit across all 6 `(obs_mode × scenario)` benchmarks.
5. **Optimiser (`hungarian_optimised`) vs Nearest-Unit Baseline**
   - Against `none`: `6/6` lower burned area.
   - Against `baseline_nearest`: `3/6` lower burned area (`2/3` full-obs, `1/3` partial-obs), `2/6` lower Objective `J` (`2/3` full-obs, `0/3` partial-obs), and **`0/6` lower travel distance** (travels farther on all 6). It is **not** claimed universally superior.
6. **Resource Capacity & Cooldown Assumptions**
   - Interpreting `capacity_cells` as extinguished burning cells inside a `3×3` tactical reach, followed by stationary cooldown (`round(cooldown_min / 10)` ticks) before capacity reset, is an explicit engineering assumption — not an official organiser rule.
7. **Blind Scenario Ground Truth Absent**
   - `BLIND01` and `BLIND02` ground-truth labels are not provided in the official dataset ZIP. Zero blind predictive accuracy is claimed.
8. **Environment & Authentication**
   - Trained `.joblib` tree artifacts require **Python `3.12.10`** + pinned **`requirements.txt`** (`scikit-learn==1.9.0`, `numpy==2.5.3`). Existing local `.venv` (`scikit-learn 1.10.0`) cannot unpickle `1.9.0` trees.
   - API runs in `disabled_local_offline_mode` unless `FIRELINE_API_KEY` is set in the environment (when set, protected endpoints enforce `X-API-Key` with HTTP `401`).
   - Stage 10 Gate `11_offline_zero_internet` reads benchmark report metadata rather than disabling OS networking inside the check.
