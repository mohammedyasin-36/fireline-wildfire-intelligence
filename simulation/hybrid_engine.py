"""Stage 5: Physics-Based Fire Propagation & Hybrid Simulation Engine.

Unifies four independently selectable and evaluable simulation modes on the
official 64 x 64 (100 m cell, 10-minute interval) contract while preserving
existing Stage 2/3/4 modules untouched:

  - Mode A: physics_only
      Empirical GroupKFold-5 logistic-transition stochastic Cellular Automaton
      driven solely by terrain, fuel, moisture, and causal wind trajectories.
  - Mode B: ml_only
      Direct causal inference from Stage 4 PredictiveEngine without CA rollout
      (explicitly marked is_complete_physical_simulation=False).
  - Mode C: hybrid_physics_ml
      Non-double-counting convex Log-Odds coupling of Physics propagation +
      Stage 4 ML predictions, with spatial frontier constraints so ML cannot
      ignite rock or disconnected remote cells.
  - Mode D: sensor_assimilated_hybrid
      Couples Physics CA + Stage 3 observation reliability/disagreement gated
      Bayesian sensor likelihood + Stage 3/4 context with strict partition
      weights (zero double-counting of observed thermal sensors, zero fake
      evidence from missing observations) + sequential forward propagation.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    INIT_COL,
    INIT_ROW,
    N_COLS,
    N_ROWS,
    NEIGHBORS,
    _build_obs_log_likelihood_by_step,
    _logsumexp_probs,
    calibrate_sensor_likelihood,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
    reconstruct_causal_wind,
    train_transition_model,
)
from predictive.engine import PredictiveEngine, TARGETS
from state_estimation.state_estimator import HiddenStateEstimator

SIMULATION_MODES = (
    "physics_only",
    "ml_only",
    "hybrid_physics_ml",
    "sensor_assimilated_hybrid",
)

STAGE5_CONFIG_PATH = config.MODELS_DIR / "predictive" / "stage5_hybrid_config.json"

# Theoretically grounded default hybrid coupling parameters (frozen WITHOUT holdout [54, 66]).
# Convex log-odds weights prevent confidence inflation & double-counting.
DEFAULT_STAGE5_CONFIG = {
    "version": "stage5_hybrid_v1.0.0",
    "fit_cutoffs_only": [18, 30, 42],
    "holdout_cutoffs_excluded": [54, 66],
    "burn_life_ticks": 7,
    "spread_prob_scale": 0.88,
    "mode_c_alpha_ml": {
        "burning_now": 0.20,
        "affected_now": 0.20,
        "new_affected_3": 0.25,
        "new_affected_6": 0.25,
    },
    "mode_c_step_beta_ml": 0.15,
    "mode_d_w_lik_in_footprint": 0.34,
    "mode_d_w_lik_outside_footprint": 0.14,
    "mode_d_alpha_ml_unobserved": {
        "burning_now": 0.20,
        "affected_now": 0.18,
        "new_affected_3": 0.22,
        "new_affected_6": 0.22,
    },
    "mode_d_observed_ml_overlap_discount": 0.65,
    "mode_d_step_beta_ml": 0.15,
    "mode_d_unobs_state_neighbor_cap": 0.12,
}


def wind_from_deg_to_unit(wind_from_deg: float) -> tuple[float, float]:
    """Converts BLACKOUT meteorological wind_from_deg to propagation unit vector (w_dr, w_dc).

    Verified convention in historical_transitions.csv & blackout_pipeline.py:
      w_dc = -sin(rad), w_dr = -cos(rad) (0 deg=from North->blows South +dr; 90 deg=from East->West -dc).
    """
    rad = np.radians(float(wind_from_deg))
    return float(-np.cos(rad)), float(-np.sin(rad))


def math_dir_to_wind_from_deg(math_dir_deg: float) -> float:
    """Converts core/sim.py math angle (0=East +dc, 90=North -dr) into BLACKOUT wind_from_deg."""
    rad = np.radians(float(math_dir_deg))
    w_dr = -np.sin(rad)
    w_dc = np.cos(rad)
    return float((np.degrees(np.arctan2(-w_dc, -w_dr)) + 360.0) % 360.0)


def wind_from_deg_to_math_dir(wind_from_deg: float) -> float:
    """Converts BLACKOUT wind_from_deg into core/sim.py math angle (0=East +dc, 90=North -dr)."""
    w_dr, w_dc = wind_from_deg_to_unit(wind_from_deg)
    return float((np.degrees(np.arctan2(-w_dr, w_dc)) + 360.0) % 360.0)


def _logit(p: np.ndarray | float, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -25.0, 25.0)
    return (1.0 / (1.0 + np.exp(-zc))).astype(np.float32)


def convex_log_odds_pool(
    p_a: np.ndarray,
    p_b: np.ndarray,
    w_b: np.ndarray | float,
    burnable: np.ndarray,
) -> np.ndarray:
    """Convex logarithmic opinion pool: (1 - w_b)*logit(p_a) + w_b*logit(p_b).

    Since weights (1 - w_b) + w_b = 1 strictly, correlated sources cannot inflate confidence.
    Non-burnable rock cells are strictly clamped to 0.0.
    """
    wb = np.clip(np.asarray(w_b, dtype=np.float64), 0.0, 1.0)
    z = (1.0 - wb) * _logit(p_a) + wb * _logit(p_b)
    return np.where(burnable, np.clip(_sigmoid(z), 0.0, 1.0), 0.0).astype(np.float32)


def compute_pairwise_neighbor_probs(
    terrain: dict,
    transition_model: LogisticRegression,
    wind_step: dict,
    prob_scale: float = 0.88,
    water_retardant: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Computes pairwise ignition probability grids along all 8 Moore neighbor vectors.

    Applies official BLACKOUT wind_from_deg convention + terrain slope + fuel + moisture
    (optionally augmented by suppressed water_retardant without modifying terrain['moist']).
    """
    elev = terrain["elev"]
    fuel = terrain["fuel"]
    moist = terrain["moist"]
    if water_retardant is not None:
        moist = np.clip(moist + 0.72 * np.clip(water_retardant, 0.0, 1.0), 0.0, 0.99)

    b0 = float(transition_model.intercept_[0])
    c_fuel, c_moist, c_slp, c_wind, c_dist = [float(x) for x in transition_model.coef_[0]]

    w_dr, w_dc = wind_from_deg_to_unit(wind_step["wind_from_deg"])
    spd = float(wind_step["speed_ms"])

    probs: list[np.ndarray] = []
    for dr, dc, dist in NEIGHBORS:
        sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
        sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
        dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
        dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)

        d_elev = elev[dr0:dr1, dc0:dc1] - elev[sr0:sr1, sc0:sc1]
        slp_deg = np.degrees(np.arctan(d_elev / dist))
        w_proj = spd * ((dr * w_dr + dc * w_dc) / (dist / 100.0))
        logit = (
            b0
            + c_fuel * fuel[dr0:dr1, dc0:dc1]
            + c_moist * moist[dr0:dr1, dc0:dc1]
            + c_slp * slp_deg
            + c_wind * w_proj
            + c_dist * dist
        )
        p = (1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))) * prob_scale
        probs.append(np.clip(p, 0.0, 0.995).astype(np.float32))
    return probs


def ca_single_step(
    state: np.ndarray,
    life: np.ndarray,
    burnable: np.ndarray,
    neighbor_probs: list[np.ndarray],
    rng: np.random.Generator,
    burn_life: int = 7,
    spread_jit: float = 1.0,
    firebreak_mask: np.ndarray | None = None,
    ml_step_hazard: np.ndarray | None = None,
    ml_step_beta: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Executes ONE exact 10-minute Cellular Automaton propagation step.

    Cell state semantics:
      0 = UNBURNED
      1 = BURNING
      2 = BURNED_OUT (cannot revert to 0 or 1!)
      3 / 4 = FIREBREAK (non-ignitable while cut)

    Returns (next_state, next_life, p_ign_phys, p_ign_final).
    """
    st = state.copy()
    lf = life.copy()
    burn = (st == 1)
    eligible = (st == 0) & burnable
    if firebreak_mask is not None:
        eligible &= (~firebreak_mask)

    stay = np.ones((N_ROWS, N_COLS), dtype=np.float32)
    if np.any(burn):
        for ni, (dr, dc, _) in enumerate(NEIGHBORS):
            sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
            sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
            dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
            dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)
            sb = burn[sr0:sr1, sc0:sc1]
            if not np.any(sb):
                continue
            p_mat = np.clip(neighbor_probs[ni] * spread_jit, 0.0, 0.995)
            stay[dr0:dr1, dc0:dc1] *= np.where(sb, 1.0 - p_mat, 1.0)

    p_phys = np.where(eligible, 1.0 - stay, 0.0).astype(np.float32)

    if ml_step_hazard is not None and np.any(np.asarray(ml_step_beta) > 0.0):
        # Strictly constrain ML transition adjustment to burnable eligible cells adjacent
        # to an active burning neighborhood (stay < 1.0 OR 5x5 neighbor of burning) so ML
        # cannot cause unphysical disconnected teleportation ignitions.
        nbr5_burn = maximum_filter(burn.astype(np.float32), size=5, mode="constant") > 0.5
        active_front = eligible & nbr5_burn & (p_phys > 1e-4)
        beta_eff = np.where(active_front, ml_step_beta, 0.0)
        p_final = convex_log_odds_pool(p_phys, ml_step_hazard, beta_eff, burnable & eligible)
    else:
        p_final = p_phys

    p_final = np.where(eligible, np.clip(p_final, 0.0, 1.0), 0.0).astype(np.float32)
    ign = eligible & (rng.random((N_ROWS, N_COLS)) < p_final)

    # Transition burning -> burned_out when remaining life hits 0; newly ignited -> burning
    lf[burn] -= 1
    st[burn & (lf <= 0)] = 2
    lf[burn & (lf <= 0)] = 0
    st[ign] = 1
    lf[ign] = burn_life

    # Enforce structural invariants unconditionally
    st[~burnable] = 0
    lf[~burnable] = 0
    if firebreak_mask is not None:
        st[firebreak_mask] = 4
        lf[firebreak_mask] = 0

    return st, lf, p_phys, p_final


def _extract_causal_sensor_summary(
    tp_scen: pd.DataFrame,
    cutoff_step: int,
    sensor_stats: dict,
) -> dict[str, np.ndarray]:
    """Extracts strictly causal sensor likelihoods, coverage, and disagreement up to cutoff_step."""
    ll_by_step = _build_obs_log_likelihood_by_step(tp_scen, cutoff_step, sensor_stats)

    obs_count = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_sum = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_sum_sq = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_burn_ll = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_out_ll = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_unb_ll = np.zeros((N_ROWS, N_COLS), dtype=np.float32)

    if len(tp_scen) > 0:
        avail_tp = tp_scen[
            (tp_scen["available_step"] <= cutoff_step)
            & (tp_scen["event_step"] <= cutoff_step)
            & tp_scen["val"].notna()
        ]
        if len(avail_tp) > 0:
            recent = avail_tp[avail_tp["event_step"] >= max(0, cutoff_step - 4)]
            if len(recent) > 0:
                rr = recent["row"].to_numpy(dtype=np.int32)
                cc = recent["col"].to_numpy(dtype=np.int32)
                vv = np.clip(recent["val"].to_numpy(dtype=np.float32), 0.0, 1.0)
                np.add.at(obs_count, (rr, cc), 1.0)
                np.add.at(obs_sum, (rr, cc), vv)
                np.add.at(obs_sum_sq, (rr, cc), vv * vv)
            for st_idx, (lb, lo, lu) in ll_by_step.items():
                age = cutoff_step - st_idx
                if 0 <= age <= 4:
                    decay = np.exp(-0.55 * age)
                    obs_burn_ll += decay * lb
                    obs_out_ll += decay * lo
                    obs_unb_ll += decay * lu

    obs_mean = obs_sum / np.maximum(obs_count, 1.0)
    obs_var = np.maximum(0.0, (obs_sum_sq / np.maximum(obs_count, 1.0)) - obs_mean ** 2)
    sensor_disagreement = np.where(obs_count >= 2.0, np.sqrt(obs_var), 0.0).astype(np.float32)
    obs_coverage = np.clip(obs_count / 3.0, 0.0, 1.0).astype(np.float32)
    obs_flag = (obs_count > 0.0).astype(np.float32)

    return {
        "obs_count": obs_count,
        "obs_flag": obs_flag,
        "obs_coverage": obs_coverage,
        "sensor_disagreement": sensor_disagreement,
        "obs_burn_ll": obs_burn_ll,
        "obs_out_ll": obs_out_ll,
        "obs_unb_ll": obs_unb_ll,
    }


def _frontier_diagnostics(p_burn: np.ndarray, p_aff: np.ndarray, wind_at_cutoff: dict) -> dict:
    """Computes spatial front centroid, extent, speed, and perimeter edges from prob grids."""
    burn_mask = p_burn >= 0.25
    aff_mask = p_aff >= 0.50

    w_dr, w_dc = wind_from_deg_to_unit(wind_at_cutoff["wind_from_deg"])
    coords = np.argwhere(burn_mask | aff_mask)
    if len(coords) > 0:
        w = np.maximum(p_burn[coords[:, 0], coords[:, 1]], 0.1)
        cent_r = float(np.average(coords[:, 0], weights=w))
        cent_c = float(np.average(coords[:, 1], weights=w))
        dr_c = coords[:, 0] - INIT_ROW
        dc_c = coords[:, 1] - INIT_COL
        proj_m = (dr_c * w_dr + dc_c * w_dc) * config.CELL_SIZE_M
        downwind_extent_m = float(max(0.0, proj_m.max()))
        cent_disp_m = float(np.hypot(cent_r - INIT_ROW, cent_c - INIT_COL) * config.CELL_SIZE_M)
    else:
        cent_r, cent_c = float(INIT_ROW), float(INIT_COL)
        downwind_extent_m = 0.0
        cent_disp_m = 0.0

    # Perimeter edges touching unaffected cells or grid border
    perim_cells = int(
        np.logical_and(
            aff_mask,
            maximum_filter((~aff_mask).astype(np.int8), size=3, mode="constant", cval=1) > 0,
        ).sum()
    )
    # Count exact 4-neighbor interface edges around aff_mask
    pad = np.pad(aff_mask.astype(np.int8), 1, mode="constant", constant_values=0)
    edges = int(
        np.abs(pad[1:, :] - pad[:-1, :]).sum()
        + np.abs(pad[:, 1:] - pad[:, :-1]).sum()
    )

    return {
        "fire_front_centroid_rc": [round(cent_r, 2), round(cent_c, 2)],
        "centroid_displacement_from_c2015_m": round(cent_disp_m, 1),
        "downwind_extent_m": round(downwind_extent_m, 1),
        "perimeter_edges_count": edges,
        "perimeter_cells_count": perim_cells,
    }


class Stage5SimulationEngine:
    """Unified Stage 5 Wildfire Propagation Engine across Modes A, B, C, and D."""

    def __init__(
        self,
        data_dir: Path = BLACKOUT_DIR,
        cfg: dict | None = None,
        load_ml: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.terrain, self.terrain_audit = load_and_clean_terrain(self.data_dir)
        self.transition_lr, self.transition_report = train_transition_model(self.data_dir)
        self.tp_clean, self.thermal_audit = clean_thermal_packets(self.data_dir)
        self.wp_clean, self.weather_audit = clean_weather_packets(self.data_dir)
        self.cal_truth = pd.read_csv(self.data_dir / "calibration_truth.csv")
        fit_cutoffs = tuple(DEFAULT_STAGE5_CONFIG["fit_cutoffs_only"])
        self.sensor_stats = calibrate_sensor_likelihood(self.tp_clean, self.cal_truth, fit_cutoffs=fit_cutoffs)

        self.ml_engine: PredictiveEngine | None = None
        self.state_est: HiddenStateEstimator | None = None
        if load_ml:
            self.ml_engine = PredictiveEngine.load()
            self.state_est = HiddenStateEstimator.load()

        if cfg is not None:
            self.cfg = json.loads(json.dumps(cfg))
        elif STAGE5_CONFIG_PATH.exists():
            self.cfg = json.loads(STAGE5_CONFIG_PATH.read_text(encoding="utf-8"))
        else:
            self.cfg = json.loads(json.dumps(DEFAULT_STAGE5_CONFIG))

        # Cache deterministic Stage 3/4 outputs ONLY for unmodified official scenario/cutoff inputs
        self._ml_cache: dict[tuple[str, int], dict] = {}

    def clear_caches(self) -> None:
        self._ml_cache.clear()

    def _ml_outputs(
        self,
        scenario_id: str,
        cutoff_step: int,
        tp_scen: pd.DataFrame,
        wp_scen: pd.DataFrame,
        terrain: dict,
    ) -> dict:
        if self.ml_engine is None or self.state_est is None:
            raise RuntimeError(
                "Stage 4 PredictiveEngine / Stage 3 HiddenStateEstimator required for ml_only / hybrid modes."
            )
        return self.ml_engine.predict_checkpoint(
            scenario_id=scenario_id,
            cutoff_step=int(cutoff_step),
            tp_clean=tp_scen,
            wp_clean=wp_scen,
            terrain=terrain,
            state_estimator=self.state_est,
        )

    def simulate_trajectory(
        self,
        initial_state: np.ndarray,
        wind_traj: list[dict],
        n_steps: int,
        mode: str = "physics_only",
        burn_life: int | None = None,
        prob_scale: float | None = None,
        spread_jit: float = 1.0,
        seed: int = 42,
        ml_step_hazard: np.ndarray | None = None,
        ml_step_beta: np.ndarray | float = 0.0,
        firebreak_mask: np.ndarray | None = None,
        water_retardant: np.ndarray | None = None,
        initial_life: np.ndarray | None = None,
        terrain: dict | None = None,
    ) -> dict:
        """Runs a deterministic-given-seed trajectory over n_steps from an arbitrary initial state.

        Supports boundary fires, multiple ignitions, pre-burned scars, active firebreaks,
        water suppression, wind shifts, and 100-step long-horizon stability benchmarks.
        """
        if mode not in SIMULATION_MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        if mode == "ml_only":
            raise ValueError("ml_only is a supervised forecast and does not run dynamic CA trajectories.")

        terr = self.terrain if terrain is None else terrain
        burnable = terr["burnable"]
        bl = int(self.cfg["burn_life_ticks"] if burn_life is None else burn_life)
        ps = float(self.cfg["spread_prob_scale"] if prob_scale is None else prob_scale)

        rng = np.random.default_rng(seed)
        st = initial_state.astype(np.int8).copy()
        st[~burnable] = 0
        if firebreak_mask is not None:
            st[firebreak_mask] = 4

        if initial_life is not None:
            lf = initial_life.astype(np.int8).copy()
        else:
            lf = np.where(st == 1, bl, 0).astype(np.int8)

        arrival_step = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)
        arrival_step[st > 0] = 0.0

        burned_series = []
        burning_series = []
        last_p_phys = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        last_p_final = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        invariant_violations = 0

        for step_idx in range(1, n_steps + 1):
            ws = wind_traj[min(step_idx - 1, len(wind_traj) - 1)]
            probs = compute_pairwise_neighbor_probs(
                terr, self.transition_lr, ws, prob_scale=ps, water_retardant=water_retardant
            )
            prev_st = st.copy()
            st, lf, p_phys, p_final = ca_single_step(
                st, lf, burnable, probs, rng,
                burn_life=bl, spread_jit=spread_jit,
                firebreak_mask=firebreak_mask,
                ml_step_hazard=ml_step_hazard,
                ml_step_beta=ml_step_beta,
            )
            # Invariant check: burned_out -> unburned/burning, or non-burnable ignition
            if np.any((prev_st == 2) & (st != 2)) or np.any(st[~burnable] != 0):
                invariant_violations += 1
            newly_reached = np.isnan(arrival_step) & ((st == 1) | (st == 2))
            arrival_step[newly_reached] = float(step_idx)

            burned_series.append(int(((st == 1) | (st == 2)).sum()))
            burning_series.append(int((st == 1).sum()))
            last_p_phys = p_phys
            last_p_final = p_final

        return {
            "final_state": st,
            "final_life": lf,
            "arrival_step": arrival_step,
            "burned_series_ha": burned_series,
            "burning_series_cells": burning_series,
            "last_step_phys_prob": last_p_phys,
            "last_step_final_prob": last_p_final,
            "invariant_violations": invariant_violations,
            "contained": not np.any(st == 1),
        }

    def run_checkpoint_simulation(
        self,
        scenario_id: str,
        cutoff_step: int,
        mode: str = "sensor_assimilated_hybrid",
        n_ensemble: int = 36,
        seed: int = 42,
        tp_override: pd.DataFrame | None = None,
        wp_override: pd.DataFrame | None = None,
        terrain_override: dict | None = None,
    ) -> dict:
        """Executes causal simulation & forecast at (scenario_id, cutoff_step) under chosen mode.

        Returns exact 4 prediction probability grids + complete Section 5 intermediate decomposition
        + operational/temporal metrics without touching holdout truth.
        """
        if mode not in SIMULATION_MODES:
            raise ValueError(f"Unknown Stage 5 mode: {mode}. Expected one of {SIMULATION_MODES}")

        terrain = self.terrain if terrain_override is None else terrain_override
        burnable = terrain["burnable"]

        tp_src = self.tp_clean if tp_override is None else tp_override
        wp_src = self.wp_clean if wp_override is None else wp_override
        tp_scen = tp_src[tp_src["scenario_id"] == scenario_id] if "scenario_id" in tp_src.columns else tp_src
        wp_scen = wp_src[wp_src["scenario_id"] == scenario_id] if "scenario_id" in wp_src.columns else wp_src

        wind_traj = reconstruct_causal_wind(wp_scen, cutoff_step=int(cutoff_step), max_step=int(cutoff_step) + 7)
        wind_at_cutoff = wind_traj[int(cutoff_step)]
        sens = _extract_causal_sensor_summary(tp_scen, cutoff_step=int(cutoff_step), sensor_stats=self.sensor_stats)

        zero_grid = np.zeros((N_ROWS, N_COLS), dtype=np.float32)

        if mode in ("hybrid_physics_ml", "sensor_assimilated_hybrid", "ml_only"):
            use_cache = (tp_override is None and wp_override is None and terrain_override is None)
            cache_key = (str(scenario_id), int(cutoff_step))
            if use_cache and cache_key in self._ml_cache:
                ml = self._ml_cache[cache_key]
            else:
                ml = self._ml_outputs(scenario_id, cutoff_step, tp_scen, wp_scen, terrain)
                if use_cache:
                    self._ml_cache[cache_key] = ml
        else:
            ml = None

        # ---- Mode B: ml_only (standalone supervised ML forecast) ----
        if mode == "ml_only":
            assert ml is not None
            pb = np.where(burnable, ml["p_burning_now"], 0.0).astype(np.float32)
            pa = np.where(burnable, np.maximum(ml["p_affected_now"], pb), 0.0).astype(np.float32)
            p3 = np.where(burnable, ml["p_new_affected_3"], 0.0).astype(np.float32)
            p6 = np.where(burnable, np.maximum(ml["p_new_affected_6"], p3), 0.0).astype(np.float32)
            pred_unc = np.clip(4.0 * pb * (1.0 - pb), 0.0, 1.0).astype(np.float32)
            diag = _frontier_diagnostics(pb, pa, wind_at_cutoff)
            elapsed_min = max(float(cutoff_step) * config.DT_MINUTES, 1.0)
            diag["spread_rate_m_per_min"] = round(float(diag["downwind_extent_m"] / elapsed_min), 3)
            return {
                "mode": "ml_only",
                "scenario_id": scenario_id,
                "cutoff_step": int(cutoff_step),
                "is_complete_physical_simulation": False,
                "ml_only_interpretation": "Direct causal supervised inference (Stage 4) over Stage 3/terrain/wind features; not a sequential CA rollout.",
                "p_burning_now": pb,
                "p_affected_now": pa,
                "p_new_affected_3": p3,
                "p_new_affected_6": p6,
                "physical_spread_prob": zero_grid,
                "ml_forecast_prob": {
                    "burning_now": pb,
                    "affected_now": pa,
                    "new_affected_3": p3,
                    "new_affected_6": p6,
                },
                "observation_reliability": ml["observation_reliability"],
                "observation_uncertainty": ml["observation_uncertainty"],
                "state_uncertainty": ml["state_uncertainty"],
                "predictive_uncertainty": pred_unc,
                "hybrid_transition_prob": np.where(burnable, np.clip(1.0 - np.power(1.0 - np.clip(p3, 0.0, 0.99), 1.0 / 3.0), 0.0, 1.0), 0.0).astype(np.float32),
                "sensor_disagreement": sens["sensor_disagreement"],
                "obs_coverage": sens["obs_coverage"],
                "obs_count": sens["obs_count"],
                "effective_weights": {"physics_mean": 0.0, "ml_mean": 1.0, "sensor_gate_mean": 0.0},
                "expected_arrival_step": np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32),
                "spread_arrival_summary": {"reached_cells": 0, "mean_arrival_step": None, "min_arrival_step": None, "median_arrival_step": None, "note": "ml_only provides horizon probabilities, not CA arrival step."},
                "expected_burned_area_ha": round(float(pa.sum()), 2),
                "expected_burning_cells": round(float(pb.sum()), 2),
                "expected_new3_cells": round(float(p3.sum()), 2),
                "expected_new6_cells": round(float(p6.sum()), 2),
                "wind_at_cutoff": wind_at_cutoff,
                "wind_trajectory": wind_traj,
                **diag,
            }

        # ---- Precompute neighbor transition matrices per step 0..cutoff+6 ----
        burn_life = int(self.cfg["burn_life_ticks"])
        prob_scale = float(self.cfg["spread_prob_scale"])
        base_probs = [
            compute_pairwise_neighbor_probs(terrain, self.transition_lr, wind_traj[s], prob_scale=prob_scale)
            for s in range(int(cutoff_step) + 7)
        ]

        ml_step_hazard = None
        ml_step_beta = 0.0
        if mode in ("hybrid_physics_ml", "sensor_assimilated_hybrid"):
            assert ml is not None
            p_ml_3 = np.clip(ml["p_new_affected_3"], 0.0, 0.995)
            ml_step_hazard = (1.0 - np.power(1.0 - p_ml_3, 1.0 / 3.0)).astype(np.float32)
            pred_unc_new3 = np.clip(4.0 * p_ml_3 * (1.0 - p_ml_3), 0.0, 1.0)
            beta_0 = float(self.cfg["mode_c_step_beta_ml"] if mode == "hybrid_physics_ml" else self.cfg["mode_d_step_beta_ml"])
            ml_step_beta = (beta_0 * (1.0 - 0.50 * pred_unc_new3)).astype(np.float32)

        # ---- Phase 1: Evolve Physics MC Ensemble t = 0 -> cutoff_step ----
        rng = np.random.default_rng(seed + int(cutoff_step) * 17)
        states_at_cutoff = np.zeros((n_ensemble, N_ROWS, N_COLS), dtype=np.int8)
        lifes_at_cutoff = np.zeros((n_ensemble, N_ROWS, N_COLS), dtype=np.int8)
        p_burn_lifes = np.zeros(n_ensemble, dtype=np.int8)
        spread_jits = np.zeros(n_ensemble, dtype=np.float32)
        arrival_sum = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        arrival_cnt = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        step_phys_accum = np.zeros((N_ROWS, N_COLS), dtype=np.float32)

        for p_idx in range(n_ensemble):
            st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
            lf = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
            if burnable[INIT_ROW, INIT_COL]:
                st[INIT_ROW, INIT_COL] = 1
                lf[INIT_ROW, INIT_COL] = burn_life

            p_bl = max(3, burn_life + int(rng.choice([-1, 0, 0, 1])))
            s_jit = float(np.clip(rng.normal(1.0, 0.08), 0.80, 1.22))
            p_burn_lifes[p_idx] = p_bl
            spread_jits[p_idx] = s_jit
            arr_t = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)
            if st[INIT_ROW, INIT_COL] == 1:
                arr_t[INIT_ROW, INIT_COL] = 0.0

            for s in range(1, int(cutoff_step) + 1):
                st, lf, p_phys_s, _ = ca_single_step(
                    st, lf, burnable, base_probs[s], rng, burn_life=p_bl, spread_jit=s_jit
                )
                newly = np.isnan(arr_t) & (st > 0)
                arr_t[newly] = float(s)
                if s == int(cutoff_step):
                    step_phys_accum += p_phys_s

            states_at_cutoff[p_idx] = st
            lifes_at_cutoff[p_idx] = lf
            reached = ~np.isnan(arr_t)
            arrival_sum[reached] += arr_t[reached]
            arrival_cnt[reached] += 1.0

        prior_burn = np.where(burnable, np.clip(np.mean(states_at_cutoff == 1, axis=0), 1e-4, 1.0 - 1e-4), 0.0).astype(np.float32)
        prior_aff = np.where(burnable, np.clip(np.mean(states_at_cutoff > 0, axis=0), 1e-4, 1.0 - 1e-4), 0.0).astype(np.float32)
        prior_out = np.clip(prior_aff - prior_burn, 1e-4, 1.0 - 1e-4).astype(np.float32)
        prior_unb = np.clip(1.0 - prior_aff, 1e-4, 1.0 - 1e-4).astype(np.float32)
        phys_spread_cutoff = np.where(burnable, step_phys_accum / n_ensemble, 0.0).astype(np.float32)

        # ---- Cutoff State Posterior Assembly by Mode ----
        if mode == "physics_only":
            post_burn_0 = prior_burn
            post_aff_0 = prior_aff
            sensor_gate = zero_grid
            w_ml_burn = zero_grid
            w_ml_aff = zero_grid
            sim_states = states_at_cutoff
            sim_lifes = lifes_at_cutoff

        elif mode == "hybrid_physics_ml":
            assert ml is not None
            pb_ml = np.clip(ml["p_burning_now"], 1e-4, 1.0 - 1e-4)
            pa_ml = np.clip(ml["p_affected_now"], 1e-4, 1.0 - 1e-4)
            u_pb = 4.0 * pb_ml * (1.0 - pb_ml)
            u_pa = 4.0 * pa_ml * (1.0 - pa_ml)
            w_ml_burn = (float(self.cfg["mode_c_alpha_ml"]["burning_now"]) * (1.0 - 0.50 * u_pb)).astype(np.float32)
            w_ml_aff = (float(self.cfg["mode_c_alpha_ml"]["affected_now"]) * (1.0 - 0.50 * u_pa)).astype(np.float32)
            post_burn_0 = convex_log_odds_pool(prior_burn, pb_ml, w_ml_burn, burnable)
            post_aff_0 = convex_log_odds_pool(prior_aff, pa_ml, w_ml_aff, burnable)
            post_aff_0 = np.maximum(post_aff_0, post_burn_0)
            sensor_gate = zero_grid
            sim_states = states_at_cutoff
            sim_lifes = lifes_at_cutoff

        else:
            # Mode D: sensor_assimilated_hybrid
            assert ml is not None
            obs_rel = np.clip(ml["observation_reliability"], 0.0, 1.0)
            disag = np.clip(sens["sensor_disagreement"], 0.0, 1.0)
            obs_flag = sens["obs_flag"]  # 1 ONLY where recent valid causal sensor packet arrived!

            # Reliability & agreement modulated Bayes gate; STRICTLY 0 when unobserved (missing != no fire!)
            w_in = float(self.cfg["mode_d_w_lik_in_footprint"])
            w_out = float(self.cfg["mode_d_w_lik_outside_footprint"])
            w_lik_base = np.where(prior_aff > 0.01, w_in, w_out).astype(np.float32)
            qual_mod = np.clip(0.45 + 0.55 * obs_rel - 0.35 * disag, 0.15, 1.0).astype(np.float32)
            sensor_gate = (obs_flag * w_lik_base * qual_mod).astype(np.float32)

            dlb = np.clip(sens["obs_burn_ll"] - sens["obs_unb_ll"], -5.0, 5.0)
            dlo = np.clip(sens["obs_out_ll"] - sens["obs_unb_ll"], -4.0, 4.0)
            lb = np.log(np.clip(prior_burn, 1e-4, 1.0 - 1e-4)) + sensor_gate * dlb
            lo = np.log(np.clip(prior_out, 1e-4, 1 - 1e-4)) + 0.25 * sensor_gate * dlo
            lu = np.log(np.clip(prior_unb, 1e-4, 1 - 1e-4))
            ass_burn, ass_out, _ = _logsumexp_probs(lb, lo, lu)
            ass_aff = np.clip(ass_burn + ass_out, 0.0, 1.0).astype(np.float32)

            # Orthogonal Stage 4 ML + Stage 3 spatial state contribution (heavily discounted where obs_flag==1 to avoid double-counting!)
            pb_ml = np.clip(ml["p_burning_now"], 1e-4, 1.0 - 1e-4)
            pa_ml = np.clip(ml["p_affected_now"], 1e-4, 1.0 - 1e-4)
            u_pb = 4.0 * pb_ml * (1.0 - pb_ml)
            u_pa = 4.0 * pa_ml * (1.0 - pa_ml)
            disc = float(self.cfg["mode_d_observed_ml_overlap_discount"])
            overlap_atten = (1.0 - disc * obs_flag).astype(np.float32)
            w_ml_burn = (float(self.cfg["mode_d_alpha_ml_unobserved"]["burning_now"]) * (1.0 - 0.50 * u_pb) * overlap_atten).astype(np.float32)
            w_ml_aff = (float(self.cfg["mode_d_alpha_ml_unobserved"]["affected_now"]) * (1.0 - 0.50 * u_pa) * overlap_atten).astype(np.float32)

            post_burn_0 = convex_log_odds_pool(ass_burn, pb_ml, w_ml_burn, burnable)
            post_aff_0 = convex_log_odds_pool(ass_aff, pa_ml, w_ml_aff, burnable)
            post_aff_0 = np.maximum(post_aff_0, post_burn_0)

            # Sequential data assimilation at cutoff_step: adjust ensemble particles slightly
            # only where strong assimilated observations detected high burning (>0.55) or suppression (<0.08)
            sim_states = states_at_cutoff.copy()
            sim_lifes = lifes_at_cutoff.copy()
            strong_ignite = burnable & (obs_flag > 0.5) & (post_burn_0 > 0.55)
            if np.any(strong_ignite):
                for p_idx in range(n_ensemble):
                    draw = rng.random((N_ROWS, N_COLS)) < post_burn_0
                    add_b = strong_ignite & draw & (sim_states[p_idx] == 0)
                    sim_states[p_idx][add_b] = 1
                    sim_lifes[p_idx][add_b] = p_burn_lifes[p_idx]

        # ---- Phase 2: Forward Propagate t = cutoff+1 .. cutoff+6 for 30m/60m Spread ----
        sum_new3 = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        sum_new6 = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        step_hyb_accum = np.zeros((N_ROWS, N_COLS), dtype=np.float32)

        for p_idx in range(n_ensemble):
            st_f = sim_states[p_idx].copy()
            lf_f = sim_lifes[p_idx].copy()
            aff_start = (st_f > 0)
            p_bl = int(p_burn_lifes[p_idx])
            s_jit = float(spread_jits[p_idx])

            for f_step in range(1, 7):
                st_f, lf_f, p_phys_f, p_final_f = ca_single_step(
                    st_f, lf_f, burnable, base_probs[int(cutoff_step) + f_step],
                    rng, burn_life=p_bl, spread_jit=s_jit,
                    ml_step_hazard=ml_step_hazard, ml_step_beta=ml_step_beta,
                )
                if f_step == 1:
                    step_hyb_accum += p_final_f
                newly_f = (~aff_start) & (st_f > 0)
                if f_step == 3:
                    sum_new3 += newly_f.astype(np.float32)
                if f_step == 6:
                    sum_new6 += newly_f.astype(np.float32)
                reached_f = (arrival_cnt == 0) & (st_f > 0)
                arrival_sum[reached_f] += float(int(cutoff_step) + f_step)
                arrival_cnt[reached_f] += 1.0

        # Conditional new-spread projection consistent with cutoff posterior
        p_sim_aff_start = np.where(burnable, np.clip(np.mean(sim_states > 0, axis=0), 0.0, 1.0), 0.0)
        p_unaff_sim = np.clip(1.0 - p_sim_aff_start, 0.02, 1.0)
        cond3 = np.clip((sum_new3 / n_ensemble) / p_unaff_sim, 0.0, 1.0)
        cond6 = np.clip((sum_new6 / n_ensemble) / p_unaff_sim, 0.0, 1.0)

        sim_new3 = np.where(burnable, np.clip((1.0 - post_aff_0) * cond3, 0.0, 1.0), 0.0).astype(np.float32)
        sim_new6 = np.where(burnable, np.clip((1.0 - post_aff_0) * cond6, 0.0, 1.0), 0.0).astype(np.float32)

        # Future-horizon ML log-odds pooling for hybrid modes (re-capped to unaffected headroom!)
        if mode == "hybrid_physics_ml":
            assert ml is not None
            p3_ml = np.clip(ml["p_new_affected_3"], 1e-4, 1.0 - 1e-4)
            p6_ml = np.clip(ml["p_new_affected_6"], 1e-4, 1.0 - 1e-4)
            w3 = (float(self.cfg["mode_c_alpha_ml"]["new_affected_3"]) * (1.0 - 0.50 * 4.0 * p3_ml * (1.0 - p3_ml))).astype(np.float32)
            w6 = (float(self.cfg["mode_c_alpha_ml"]["new_affected_6"]) * (1.0 - 0.50 * 4.0 * p6_ml * (1.0 - p6_ml))).astype(np.float32)
            post_new3 = convex_log_odds_pool(sim_new3, p3_ml, w3, burnable)
            post_new6 = convex_log_odds_pool(sim_new6, p6_ml, w6, burnable)
        elif mode == "sensor_assimilated_hybrid":
            assert ml is not None
            p3_ml = np.clip(ml["p_new_affected_3"], 1e-4, 1.0 - 1e-4)
            p6_ml = np.clip(ml["p_new_affected_6"], 1e-4, 1.0 - 1e-4)
            disc = float(self.cfg["mode_d_observed_ml_overlap_discount"])
            overlap_atten = (1.0 - 0.35 * disc * sens["obs_flag"]).astype(np.float32)
            w3 = (float(self.cfg["mode_d_alpha_ml_unobserved"]["new_affected_3"]) * (1.0 - 0.50 * 4.0 * p3_ml * (1.0 - p3_ml)) * overlap_atten).astype(np.float32)
            w6 = (float(self.cfg["mode_d_alpha_ml_unobserved"]["new_affected_6"]) * (1.0 - 0.50 * 4.0 * p6_ml * (1.0 - p6_ml)) * overlap_atten).astype(np.float32)
            post_new3 = convex_log_odds_pool(sim_new3, p3_ml, w3, burnable)
            post_new6 = convex_log_odds_pool(sim_new6, p6_ml, w6, burnable)
        else:
            post_new3, post_new6 = sim_new3, sim_new6
            w3, w6 = zero_grid, zero_grid

        # Mild spatial coherence smoothing preserving sharp boundaries & invariants
        post_burn = np.where(burnable, 0.86 * post_burn_0 + 0.14 * gaussian_filter(post_burn_0, 0.65), 0.0)
        post_aff = np.where(burnable, 0.90 * post_aff_0 + 0.10 * gaussian_filter(post_aff_0, 0.60), 0.0)
        post_new3 = np.where(burnable, 0.85 * post_new3 + 0.15 * gaussian_filter(post_new3, 0.65), 0.0)
        post_new6 = np.where(burnable, 0.85 * post_new6 + 0.15 * gaussian_filter(post_new6, 0.65), 0.0)

        post_burn = np.clip(post_burn, 1e-5, 1.0 - 1e-5)
        post_aff = np.clip(np.maximum(post_aff, post_burn), 1e-5, 1.0 - 1e-5)
        unaff_headroom = np.clip(1.0 - post_aff, 0.0, 1.0)
        post_new3 = np.clip(np.minimum(post_new3, unaff_headroom), 0.0, 1.0)
        post_new6 = np.clip(np.maximum(np.minimum(post_new6, unaff_headroom), post_new3), 0.0, 1.0)

        post_burn[~burnable] = 0.0
        post_aff[~burnable] = 0.0
        post_new3[~burnable] = 0.0
        post_new6[~burnable] = 0.0

        obs_rel = ml["observation_reliability"] if ml is not None else zero_grid
        obs_unc = ml["observation_uncertainty"] if ml is not None else np.clip(1.0 - sens["obs_coverage"], 0.0, 1.0).astype(np.float32)
        state_unc = (
            ml["state_uncertainty"]
            if ml is not None
            else np.clip(4.0 * post_burn * (1.0 - post_burn) * (0.45 + 0.55 * (1.0 - sens["obs_coverage"])), 0.0, 1.0).astype(np.float32)
        )
        pred_unc = (
            np.clip(4.0 * ml["p_burning_now"] * (1.0 - ml["p_burning_now"]), 0.0, 1.0).astype(np.float32)
            if ml is not None
            else zero_grid
        )
        hybrid_trans = np.where(burnable, step_hyb_accum / n_ensemble, 0.0).astype(np.float32)

        exp_arr = np.where(arrival_cnt > 0, arrival_sum / np.maximum(arrival_cnt, 1.0), np.nan).astype(np.float32)
        valid_arr = exp_arr[~np.isnan(exp_arr)]
        arr_summary = {
            "reached_cells": int(len(valid_arr)),
            "min_arrival_step": round(float(valid_arr.min()), 2) if len(valid_arr) else None,
            "mean_arrival_step": round(float(valid_arr.mean()), 2) if len(valid_arr) else None,
            "median_arrival_step": round(float(np.median(valid_arr)), 2) if len(valid_arr) else None,
        }
        diag = _frontier_diagnostics(post_burn, post_aff, wind_at_cutoff)
        elapsed_min = max(float(cutoff_step) * config.DT_MINUTES, 1.0)
        diag["spread_rate_m_per_min"] = round(float(diag["downwind_extent_m"] / elapsed_min), 3)

        # Also return raw physics arrays alongside hybrid outputs so physics/ML remain separable
        phys_burn = np.where(burnable, prior_burn, 0.0).astype(np.float32)
        phys_aff = np.where(burnable, prior_aff, 0.0).astype(np.float32)
        phys_new3 = np.where(burnable, np.clip((1.0 - prior_aff) * cond3, 0.0, 1.0), 0.0).astype(np.float32) if mode == "physics_only" else zero_grid
        phys_new6 = np.where(burnable, np.clip((1.0 - prior_aff) * cond6, 0.0, 1.0), 0.0).astype(np.float32) if mode == "physics_only" else zero_grid

        return {
            "mode": mode,
            "scenario_id": scenario_id,
            "cutoff_step": int(cutoff_step),
            "is_complete_physical_simulation": True,
            "p_burning_now": post_burn.astype(np.float32),
            "p_affected_now": post_aff.astype(np.float32),
            "p_new_affected_3": post_new3.astype(np.float32),
            "p_new_affected_6": post_new6.astype(np.float32),
            "physical_spread_prob": phys_spread_cutoff,
            "physics_baseline_grids": {
                "burning_now": phys_burn,
                "affected_now": phys_aff,
                "new_affected_3": phys_new3 if mode == "physics_only" else sim_new3,
                "new_affected_6": phys_new6 if mode == "physics_only" else sim_new6,
            },
            "ml_forecast_prob": {
                "burning_now": np.where(burnable, ml["p_burning_now"], 0.0).astype(np.float32) if ml is not None else zero_grid,
                "affected_now": np.where(burnable, ml["p_affected_now"], 0.0).astype(np.float32) if ml is not None else zero_grid,
                "new_affected_3": np.where(burnable, ml["p_new_affected_3"], 0.0).astype(np.float32) if ml is not None else zero_grid,
                "new_affected_6": np.where(burnable, ml["p_new_affected_6"], 0.0).astype(np.float32) if ml is not None else zero_grid,
            },
            "observation_reliability": obs_rel,
            "observation_uncertainty": obs_unc,
            "state_uncertainty": state_unc,
            "predictive_uncertainty": pred_unc,
            "hybrid_transition_prob": hybrid_trans,
            "sensor_disagreement": sens["sensor_disagreement"],
            "obs_coverage": sens["obs_coverage"],
            "obs_count": sens["obs_count"],
            "effective_weights": {
                "physics_burning_mean": round(float(1.0 - np.mean(w_ml_burn[burnable])), 4),
                "ml_burning_mean": round(float(np.mean(w_ml_burn[burnable])), 4),
                "sensor_gate_observed_mean": round(float(sensor_gate[sens["obs_flag"] > 0.5].mean()), 4) if np.any(sens["obs_flag"] > 0.5) else 0.0,
                "ml_step_beta_mean": round(float(np.mean(ml_step_beta[burnable])) if isinstance(ml_step_beta, np.ndarray) else float(ml_step_beta), 4),
            },
            "expected_arrival_step": exp_arr,
            "spread_arrival_summary": arr_summary,
            "expected_burned_area_ha": round(float(post_aff.sum()), 2),
            "expected_burning_cells": round(float(post_burn.sum()), 2),
            "expected_new3_cells": round(float(post_new3.sum()), 2),
            "expected_new6_cells": round(float(post_new6.sum()), 2),
            "wind_at_cutoff": wind_at_cutoff,
            "wind_trajectory": wind_traj,
            **diag,
        }


def build_hybrid_architecture_spec_and_freeze(save: bool = True) -> dict:
    """Validates frozen Stage 5 coupling hyperparameters strictly on CAL01 fit [18, 30, 42]
    ONLY (never touching [54, 66]), writes models/predictive/stage5_hybrid_config.json and
    reports/stage5_hybrid_architecture.json.
    """
    engine = Stage5SimulationEngine(cfg=DEFAULT_STAGE5_CONFIG)
    fit_cutoffs = tuple(DEFAULT_STAGE5_CONFIG["fit_cutoffs_only"])
    cal_truth = engine.cal_truth

    # Compare modes on CAL01 FIT [18, 30, 42] strictly as sanity check for frozen theory weights
    fit_scores: dict[str, dict] = {}
    for m in SIMULATION_MODES:
        briers = {t: [] for t in TARGETS}
        losses = {t: [] for t in TARGETS}
        for cs in fit_cutoffs:
            out = engine.run_checkpoint_simulation("CAL01", cs, mode=m, n_ensemble=24, seed=42)
            g = cal_truth[cal_truth["cutoff_step"] == cs].copy()
            g["idx"] = g["cell_id"].str[1:].astype(int)
            g = g.sort_values("idx").reset_index(drop=True)
            for tgt in TARGETS:
                p = np.clip(out[f"p_{tgt}"].ravel(), 1e-5, 1.0 - 1e-5)
                y = g[tgt].to_numpy(dtype=int)
                briers[tgt].append(brier_score_loss(y, p))
                losses[tgt].append(log_loss(y, p, labels=[0, 1]))
        fit_scores[m] = {
            tgt: {
                "mean_fit_brier": round(float(np.mean(briers[tgt])), 5),
                "mean_fit_log_loss": round(float(np.mean(losses[tgt])), 5),
            }
            for tgt in TARGETS
        }

    cfg_out = json.loads(json.dumps(DEFAULT_STAGE5_CONFIG))
    cfg_out["frozen_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    arch_report = {
        "generated_at_utc": cfg_out["frozen_at_utc"],
        "stage5_config": cfg_out,
        "coupling_formulation": {
            "operator": "Convex Logarithmic Opinion Pool: logit(p_hyb) = (1 - w) * logit(p_phys) + w * logit(p_ml)",
            "double_counting_prevention": [
                "Convex pooling weights sum strictly to 1.0 (never additive log-odds inflation across correlated inputs).",
                "Mode C (hybrid_physics_ml) uses Stage 4 ML + Physics only (no direct Stage 3 LLR).",
                "Mode D (sensor_assimilated_hybrid) partitions observed vs unobserved evidence: observed cells receive reliability/disagreement-gated Bayesian thermal LLR while Stage 4 ML weight is discounted by (1 - 0.65 * obs_flag) so observed thermal packets are not counted twice.",
                "Step-level Mode C/D hazard ml_step_hazard is applied strictly within burnable eligible 5x5 neighborhoods of active burning cells where physics frontier p_phys > 1e-4 (prevents non-physical sparks in isolated or rock cells).",
            ],
            "missing_observation_policy": "When obs_flag == 0, sensor_gate == 0.0 strictly. Missing sensor readings emit zero Bayesian log-likelihood shift and never represent evidence of absence of fire.",
            "non_burnable_and_state_semantics": [
                "Rock cells (burnable == False) are forced to 0.0 probability on all horizons and cannot ignite in CA steps.",
                "affected_now >= burning_now enforced.",
                "new_affected_k <= (1 - affected_now) and new_affected_6 >= new_affected_3 enforced monotonically.",
                "BURNED_OUT (state=2) cells never transition back to UNBURNED (0) or BURNING (1).",
            ],
        },
        "seven_edge_case_responses": {
            "1_high_phys_high_ml": "Convex log-odds agrees strongly near 1.0 without overflowing [0, 1].",
            "2_high_phys_low_ml": "Physics retains primary share (1 - w >= 0.75) while bounded uncertainty-weighted ML pulls extreme confidence slightly inward instead of multiplying to 0.",
            "3_low_phys_high_ml": "On adjacent front cells, positive ML logit nudges step/frontier ignition probability higher; away from active front/rock, causal constraint blocks non-physical ignition.",
            "4_conflicting_sensors": "High sensor_disagreement lowers observation_reliability and shrinks qual_mod toward 0.15, dampening noisy LLR spikes.",
            "5_no_sensor_observations": "obs_flag == 0 sets direct sensor_gate = 0.0 so model relies cleanly on causal physics + non-sensor context without falsely assuming safety.",
            "6_sudden_wind_shift": "CA recomputes all 8-neighbor projections from reconstruct_causal_wind(wp, cutoff) at every step; hybrid follows shifted spread direction immediately.",
            "7_non_burnable_terrain": "burnable == False zeros all 4 probabilities, transition susceptibilities, and CA ignition eligibility unconditionally.",
        },
        "cal01_fit_18_30_42_only_sanity_check": fit_scores,
        "holdout_leakage_statement": "CAL01 checkpoints [54, 66] and BLIND01/BLIND02 were strictly excluded when choosing and freezing this architecture.",
    }

    if save:
        STAGE5_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        STAGE5_CONFIG_PATH.write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")
        rep_dir = config.BASE_DIR / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "stage5_hybrid_architecture.json").write_text(
            json.dumps(arch_report, indent=2), encoding="utf-8"
        )
    return arch_report


if __name__ == "__main__":
    rep = build_hybrid_architecture_spec_and_freeze(save=True)
    print(json.dumps(rep["cal01_fit_18_30_42_only_sanity_check"], indent=2))
