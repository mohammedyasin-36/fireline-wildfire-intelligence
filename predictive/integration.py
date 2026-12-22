"""Stage 4 Integration Adapters for FIRELINE & THE BLACKOUT.

Exposes clean, non-invasive integration helpers so Stage 4 PredictiveEngine outputs can be
consumed independently by:
  1. Physics-based fire propagation (pairwise transition susceptibility grid)
  2. Multi-agent firefighting & resource allocation (MultiAgentCoordinator belief/cone/uncertainty)
  3. THE BLACKOUT causal checkpoint simulation & API (/api/stage4/*)
  4. Interactive Dashboard visualization (distinct Stage 4 AI overlay layers)

Strict separation guarantee:
  Stage 4 ML predictions are ALWAYS kept in dedicated keys separate from physics simulation
  outputs so ML and physics contributions can be evaluated independently without modifying the
  existing containment algorithm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    N_COLS,
    N_ROWS,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
)
from state_estimation.state_estimator import HiddenStateEstimator
from predictive.engine import PredictiveEngine, TARGETS
from predictive.features import build_stage4_checkpoint_features
from predictive.transition_model import load_transition_bundle, predict_transition_probs

REPORTS_DIR = config.BASE_DIR / "reports"


class Stage4RuntimeService:
    """Lazy-cached runtime connector serving Stage 4 predictions and MAS advisories."""

    def __init__(self, data_dir: Path = BLACKOUT_DIR):
        self.data_dir = data_dir
        self._engine: PredictiveEngine | None = None
        self._state_est: HiddenStateEstimator | None = None
        self._terrain: dict | None = None
        self._tp_clean: pd.DataFrame | None = None
        self._wp_clean: pd.DataFrame | None = None

    def ensure_loaded(self) -> None:
        if self._engine is None:
            self._engine = PredictiveEngine.load()
        if self._state_est is None:
            self._state_est = HiddenStateEstimator.load()
        if self._terrain is None:
            self._terrain, _ = load_and_clean_terrain(self.data_dir)
        if self._tp_clean is None:
            self._tp_clean, _ = clean_thermal_packets(self.data_dir)
        if self._wp_clean is None:
            self._wp_clean, _ = clean_weather_packets(self.data_dir)

    def predict_checkpoint_for_api(self, scenario_id: str, cutoff_step: int) -> dict:
        """Causal ML-only forecast payload for API/dashboard consumption (distinct from physics ensemble)."""
        self.ensure_loaded()
        assert self._engine is not None and self._state_est is not None
        assert self._terrain is not None and self._tp_clean is not None and self._wp_clean is not None

        res = self._engine.predict_checkpoint(
            scenario_id=scenario_id,
            cutoff_step=int(cutoff_step),
            tp_clean=self._tp_clean,
            wp_clean=self._wp_clean,
            terrain=self._terrain,
            state_estimator=self._state_est,
        )
        advisory = self._engine.to_agent_advisory_grids(res["features"])
        return {
            "source": "stage4_predictive_ml_engine",
            "scenario_id": scenario_id,
            "cutoff_step": int(cutoff_step),
            "cutoff_minute": int(cutoff_step * config.DT_MINUTES),
            "truth_available_note": (
                "CAL01 fit/holdout truth exists in calibration_truth.csv"
                if scenario_id == "CAL01"
                else "Blind scenario: no ground truth available; causal ML inference only."
            ),
            "model_ids": res["model_ids"],
            "thresholds": {
                t: float(self._engine.bundles[t]["decision_threshold"])
                for t in TARGETS
            },
            "expected_counts": {
                "burning_now": round(float(res["p_burning_now"].sum()), 1),
                "affected_now": round(float(res["p_affected_now"].sum()), 1),
                "new_affected_3": round(float(res["p_new_affected_3"].sum()), 1),
                "new_affected_6": round(float(res["p_new_affected_6"].sum()), 1),
            },
            "ml_layers": {
                "ml_burning_now": np.round(res["p_burning_now"], 4).tolist(),
                "ml_affected_now": np.round(res["p_affected_now"], 4).tolist(),
                "ml_new_affected_3": np.round(res["p_new_affected_3"], 4).tolist(),
                "ml_new_affected_6": np.round(res["p_new_affected_6"], 4).tolist(),
                "observation_reliability": np.round(res["observation_reliability"], 4).tolist(),
                "observation_uncertainty": np.round(res["observation_uncertainty"], 4).tolist(),
                "advisory_uncertainty": np.round(advisory["uncertainty"], 4).tolist(),
            },
        }

    def get_mas_dispatch_inputs(self, scenario_id: str, cutoff_step: int) -> dict[str, np.ndarray]:
        """Returns 64x64 arrays compatible with core.agents.MultiAgentCoordinator.step()."""
        self.ensure_loaded()
        assert self._engine is not None and self._state_est is not None
        assert self._terrain is not None and self._tp_clean is not None and self._wp_clean is not None

        feat_df = build_stage4_checkpoint_features(
            tp_clean=self._tp_clean,
            wp_clean=self._wp_clean,
            terrain=self._terrain,
            state_estimator=self._state_est,
            transition_bundle=self._engine.transition_bundle,
            scenario_id=scenario_id,
            cutoff_step=int(cutoff_step),
        )
        adv = self._engine.to_agent_advisory_grids(feat_df)
        pb = adv["burning_now"]
        pa = adv["affected_now"]
        burnable = feat_df["burnable"].to_numpy(dtype=bool).reshape(N_ROWS, N_COLS)

        belief_state = np.full((N_ROWS, N_COLS), config.STATE_UNBURNED, dtype=np.int8)
        belief_state[~burnable] = config.STATE_NO_FUEL
        belief_state[pa >= 0.50] = config.STATE_BURNED
        burn_thr = float(self._engine.bundles["burning_now"]["decision_threshold"])
        belief_state[pb >= burn_thr] = config.STATE_BURNING

        return {
            "belief_state": belief_state,
            "uncertainty": adv["uncertainty"],
            "risk_cone": adv["risk_cone_60m"],
            "risk_cone_30m": adv["risk_cone_30m"],
            "static_risk": pb,
            "observation_reliability": adv["observation_reliability"],
        }

    def get_physics_transition_susceptibility(
        self,
        world: dict,
        wind_speed_ms: float = 8.0,
        wind_dir_deg: float = 45.0,
    ) -> np.ndarray:
        """Scores per-cell one-step ignition susceptibility via Stage 4B transition_model.joblib."""
        tb = load_transition_bundle()
        fuel = world["fuel"].ravel().astype(np.float32)
        moist = world["moisture"].ravel().astype(np.float32)
        elev = world.get("elevation")
        if elev is not None:
            dz_dr, dz_dc = np.gradient(elev.astype(np.float32), float(config.CELL_SIZE_M))
            rad = np.radians(float(wind_dir_deg))
            w_dr, w_dc = -np.cos(rad), -np.sin(rad)
            slope_dir = np.degrees(np.arctan(dz_dr * w_dr + dz_dc * w_dc)).ravel().astype(np.float32)
        else:
            slope_dir = world.get("slope", np.zeros((N_ROWS, N_COLS), dtype=np.float32)).ravel().astype(np.float32)
        burnable = (fuel > 0.01)
        df_in = pd.DataFrame({
            "fuel_density": fuel,
            "moisture": moist,
            "moisture_missing": np.zeros(len(fuel), dtype=np.float32),
            "slope_deg": slope_dir,
            "wind_toward_target_ms": np.full(len(fuel), float(wind_speed_ms), dtype=np.float32),
            "distance_m": np.full(len(fuel), 100.0, dtype=np.float32),
        })
        p = predict_transition_probs(tb, df_in)
        p = np.where(burnable, p, 0.0).reshape(N_ROWS, N_COLS).astype(np.float32)
        return p


def load_stage4_reports_summary() -> dict:
    """Loads persisted Stage 4 evaluation reports cleanly when available."""
    out = {}
    for key, fname in (
        ("comparison", "stage4_model_comparison.json"),
        ("calibration", "stage4_calibration_report.json"),
        ("holdout", "stage4_holdout_validation.json"),
        ("redteam", "stage4_redteam_report.json"),
    ):
        p = REPORTS_DIR / fname
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out
