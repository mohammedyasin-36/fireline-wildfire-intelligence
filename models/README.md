# Trained Models Directory Guide

> **Compatibility Requirement**: All `.joblib` artifacts were trained and verified with **Python `3.12.10` / `scikit-learn==1.9.0` / `NumPy==2.5.3`**. Always run from the `fireline_system/` package root so pickled module references (e.g. `predictive.engine`) resolve cleanly.

- **`active_risk_model.joblib`, `baseline_model.joblib`, `model_metadata.json`** — Engine A static ignition risk classifier & baseline metadata.
- **`state_estimation/stage3_state_estimator.joblib`** — Stage 3 Random Forest hidden-state estimator (trained on `CAL01` fit `[18, 30, 42]`).
- **`predictive/transition_model.joblib`** — `GroupKFold-5` one-step ignition transition learner (`12,000` dedup pairs across `120` scenarios).
- **`predictive/model_burning_now.joblib`** — Stage 4 `burning_now` model (Sigmoid Platt calibrated, fit strictly on `[18, 30, 42]`).
- **`predictive/model_affected_now.joblib`** — Stage 4 `affected_now` model.
- **`predictive/model_new_affected_3.joblib`** — Stage 4 `30-minute` new-spread model.
- **`predictive/model_new_affected_6.joblib`** — Stage 4 `60-minute` new-spread model.
- **`predictive/stage5_hybrid_config.json`** — Frozen Stage 5 convex Log-Odds coupling configuration (fit without holdout `[54, 66]`).
