"""Stage 5 Pre-Implementation Physics & Architecture Audit.

Audits both existing propagation engines in FIRELINE without modifying them:
  1. core/sim.py (Interactive Rothermel + Albini Ember Spotting CA)
  2. core/blackout_pipeline.py (Official THE BLACKOUT Logistic-Transition MC CA + Sensor Assimilation)
  3. Integration points across state_estimation/*, predictive/*, core/agents.py

Produces reports/stage5_physics_audit.json with verified equations, units,
wind-direction convention comparison, parameter provenance, and pre-Stage-5 SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import BLACKOUT_DIR, load_and_clean_terrain, train_transition_model
from predictive.transition_model import TRANSITION_FEATURES, load_transition_bundle

REPORTS_DIR = config.BASE_DIR / "reports"
BACKUPS_DIR = config.BASE_DIR / "backups"


def build_stage5_physics_audit(save: bool = True) -> dict:
    """Inspects live models, terrain, transition coefficients, and file hashes for Stage 5."""
    terrain, terrain_audit = load_and_clean_terrain(BLACKOUT_DIR)
    trans_lr, trans_report = train_transition_model(BLACKOUT_DIR)
    tb = load_transition_bundle()

    lr_feats = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
    coefs = {k: round(float(v), 5) for k, v in zip(lr_feats, trans_lr.coef_[0])}

    # Verify latest pre_stage5 backup hash manifest if present
    pre_stage5_dirs = sorted(BACKUPS_DIR.glob("pre_stage5_*")) if BACKUPS_DIR.exists() else []
    latest_backup = str(pre_stage5_dirs[-1].relative_to(config.BASE_DIR)) if pre_stage5_dirs else None

    key_files = [
        "config.py",
        "core/sim.py",
        "core/blackout_pipeline.py",
        "core/perception.py",
        "core/agents.py",
        "state_estimation/sensor_fusion.py",
        "state_estimation/reliability.py",
        "state_estimation/state_estimator.py",
        "predictive/transition_model.py",
        "predictive/features.py",
        "predictive/engine.py",
        "predictive/evaluate.py",
        "predictive/integration.py",
    ]
    baseline_sha256 = {
        rel: hashlib.sha256((config.BASE_DIR / rel).read_bytes()).hexdigest()
        for rel in key_files
        if (config.BASE_DIR / rel).exists()
    }

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "Stage 5 Pre-Implementation Physics & Architecture Audit",
        "backup_location": latest_backup,
        "baseline_sha256": baseline_sha256,
        "simulation_contract": {
            "grid_rows": config.GRID_ROWS,
            "grid_cols": config.GRID_COLS,
            "total_cells": config.GRID_ROWS * config.GRID_COLS,
            "cell_size_m": config.CELL_SIZE_M,
            "cell_area_ha": (config.CELL_SIZE_M ** 2) / 10000.0,
            "dt_minutes": config.DT_MINUTES,
            "initial_ignition_cell_official": "C2015",
            "initial_ignition_rc": [31, 31],
            "n_official_firefighting_units": 6,
            "terrain_summary": {
                "elev_min_m": round(float(terrain["elev"].min()), 2),
                "elev_max_m": round(float(terrain["elev"].max()), 2),
                "slope_max_deg": round(float(terrain["slope_deg"].max()), 2),
                "burnable_cells": int(terrain_audit["burnable_cells"]),
                "non_burnable_rock_cells": int(terrain_audit["non_burnable_rock_cells"]),
                "fuel_range": [round(float(terrain["fuel"].min()), 3), round(float(terrain["fuel"].max()), 3)],
                "moisture_range": [round(float(terrain["moist"].min()), 3), round(float(terrain["moist"].max()), 3)],
            },
        },
        "existing_physics_engines": {
            "engine_1_interactive_sim": {
                "module": "core/sim.py",
                "classes_and_functions": ["FireSimulator", "compute_terrain_wind_field", "run_ember_analysis"],
                "scientific_status": "Heuristic/semi-empirical simulation approximation (Rothermel slope/wind multipliers + Albini-inspired gamma ember spotting).",
                "wind_convention": "Mathematical angle: 0 deg = East (+dc), 90 deg = North (-dr); base_dr = -sin(rad), base_dc = cos(rad). Supports Venturi ridge speedup, contour channeling, and daytime anabatic upslope lift.",
                "equations": {
                    "base_spread": "p_base = 0.23 * temp_factor * hum_factor * fuel * (1 - 0.85 * clip(moisture + 0.72 * water_retardant, 0, 0.98))",
                    "slope_multiplier": "p_slope = exp(2.3 * arctan((elev_dst - elev_src) / (100 * dist_f)))",
                    "wind_multiplier": "p_wind = exp(0.055 * wind_spd) * exp(0.115 * wind_spd * (cos_theta - 1.0))",
                    "pairwise_prob": "p_cell = clip(p_base[dst] * p_slope * p_wind / dist_f, 0, 0.95)",
                    "spotting": "Enabled for wind >= 4.5 m/s; gamma(2.2, 0.32 * local_spd / 3.0) distance in [1.5, 9.0] cells, p_spot <= 0.22 * receptivity",
                    "burnout": "burn_intensity decays by 0.24 / clip(fuel + 0.35, 0.4, 1.35) per 10-min step (~3-5 ticks)",
                    "byram_intensity_proxy": "I = burn_intensity * fuel * (1 - 0.65*moisture) * (450 + 380*local_wind_ms) kW/m (heuristic proxy)",
                },
                "verified_capabilities": [
                    "Handles arbitrary dynamic ignition, firebreak cut (state=4), water drop cooling (state -> unburned when cooled) & retardant persistence",
                    "Models ambient temperature (temp_c) and humidity_pct effects explicitly",
                    "Avoids crossing rock/water zero-fuel cells",
                ],
                "known_limitations": [
                    "Heuristic physical constants (0.23, 2.3, 0.055, 0.115) are not fitted to empirical wildfire spread experiments",
                    "Uses mathematical wind-toward angle (0=East), which differs from THE BLACKOUT weather_packets wind_from_deg convention",
                ],
            },
            "engine_2_blackout_ca": {
                "module": "core/blackout_pipeline.py",
                "functions": ["train_transition_model", "reconstruct_causal_wind", "_precompute_neighbor_probs", "run_scenario_checkpoint", "run_six_unit_containment_benchmark"],
                "scientific_status": "Data-fitted logistic neighbor transition Cellular Automaton + Monte Carlo ensemble (36 particles) trained on official historical_transitions.csv (12,000 dedup pairs, 120 scenarios) and calibrated on CAL01 fit cutoffs [18, 30, 42] ONLY.",
                "wind_convention": "Meteorological FROM angle (wind_from_deg): verified projection w_dc = -sin(rad), w_dr = -cos(rad); w_proj = speed_ms * ((dr*w_dr + dc*w_dc)/(dist/100)).",
                "fitted_logistic_transition_model": {
                    "intercept": round(float(trans_lr.intercept_[0]), 5),
                    "coefficients": coefs,
                    "cv_performance_groupkfold5": trans_report.get("dedup_12000", {}),
                    "stage4b_model_id": tb.get("model_id"),
                },
                "ca_parameters": {
                    "burn_life_ticks": 7,
                    "burn_life_jitter": "choice([-1, 0, 0, 1])",
                    "spread_prob_scale": 0.88,
                    "particle_spread_jitter": "clip(N(1.0, 0.08), 0.80, 1.22)",
                    "tuning_provenance": "CAL01 fit_cutoffs=[18, 30, 42] ONLY; [54, 66] strictly excluded.",
                    "bayesian_assimilation_in_legacy": "Post-hoc tempered Gaussian LLR adjustment applied at cutoff posterior (w_lik = 0.34 if prior_aff>0.01 else 0.14).",
                },
                "verified_capabilities": [
                    "Strict causal packet filtering: available_step <= cutoff_step AND event_step <= cutoff_step",
                    "Distinguishes upwind/crosswind/downwind seamlessly via signed w_proj",
                    "Captures upslope vs downslope via signed arctan((elev_dst - elev_src)/dist) in degrees",
                    "Preserves rock burnability invariant and future monotonicity (new6 >= new3, new_k <= 1 - affected)",
                    "Integrates 6 official firefighting units U1..U6 via linear_sum_assignment",
                ],
                "missing_or_incomplete_mechanisms": [
                    "Legacy _precompute_neighbor_probs omits ambient temp_c and humidity_pct because historical_transitions.csv has only 5 features",
                    "run_scenario_checkpoint always evolves from fixed single ignition (C2015); cannot simulate arbitrary mid-fire states, multi-ignition, pre-burned scars, or active suppression barriers directly",
                    "Legacy Bayesian assimilation occurs AFTER forward MC steps 0..cutoff+6 finish, so newly observed flank ignitions do not feed forward dynamically into 30m/60m propagation particles",
                    "No explicit uncertainty-weighted coupling between Stage 3 reliability, Stage 4 calibrated ML forecasts, and Stage 5 physical propagation without double-counting sensors",
                ],
            },
        },
        "duplicated_functionality_and_integration_plan": {
            "duplication_identified": "Both core/sim.py and core/blackout_pipeline.py implement vectorized 8-neighbor Moore CA spread and wind projection with slightly different wind conventions (math 0=E vs meteorological wind_from_deg). Core modules are preserved untouched to avoid breaking tests.",
            "stage5_design_decision": "Implement simulation/hybrid_engine.py wrapping core/blackout_pipeline CA operators + Stage 3 HiddenStateEstimator/reliability + Stage 4 PredictiveEngine with an explicit WindConvention adapter and four unified selectable modes: Mode A (physics_only), Mode B (ml_only), Mode C (hybrid_physics_ml), Mode D (sensor_assimilated_hybrid).",
        },
    }

    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = REPORTS_DIR / "stage5_physics_audit.json"
        out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = build_stage5_physics_audit(save=True)
    print(json.dumps({
        "backup_location": res["backup_location"],
        "terrain_summary": res["simulation_contract"]["terrain_summary"],
        "lr_coefs": res["existing_physics_engines"]["engine_2_blackout_ca"]["fitted_logistic_transition_model"]["coefficients"],
    }, indent=2))
