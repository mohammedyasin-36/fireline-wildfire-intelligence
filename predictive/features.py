"""Stage 4: Causal Multi-Source Feature Engineering & Provenance Schema.

Builds the exact 4,096-cell feature table per (scenario_id, cutoff_step) using ONLY:
  1. Static cleaned terrain (core_reference/terrain.csv -> load_and_clean_terrain)
  2. Causal thermal packets (available_step <= cutoff_step & event_step <= cutoff_step)
  3. Causal weather packets (available_step <= cutoff_step & event_step <= cutoff_step)
  4. Causal Stage 3 hidden-state reconstructions:
       - Leave-One-Checkpoint-Out OOF predictions on CAL01 training checkpoints [18, 30, 42]
       - Full [18, 30, 42] Stage 3 estimator for holdout [54, 66], blind scenarios, and inference
  5. Translation-invariant wind-aligned front distance, cosine exposure, causal Dijkstra
     arrival time, and 1-step Stage 4B transition_model spread potential.

Anti-leakage & generalization guards:
  - Excludes row, col, scenario_id, cutoff_step, and dist_c2015_cells.
  - Bounds observation_age to finite recency [0, 12] so unobserved cells cannot encode cutoff_step.
  - Incorporates wind speed, wind shift, temp, and humidity exclusively through spatially
    localized terrain/fire interaction terms rather than global checkpoint-constant scalars
    (which take only 3 distinct values in [18, 30, 42] and overfit linear intercepts).
    Diagnostic scalar columns (wind_speed_ms, wind_from_deg, temp_c, humidity_pct,
    wind_shift_deg_6steps) remain attached to the output frame for auditing.
"""

from __future__ import annotations

import heapq
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, map_coordinates, maximum_filter, uniform_filter

sys.path.append(str(Path(__file__).resolve().parent.parent))
from core.blackout_pipeline import NEIGHBORS, N_COLS, N_ROWS, reconstruct_causal_wind
from state_estimation.reliability import calibrate_source_reliability, compute_cell_reliability
from state_estimation.sensor_fusion import build_checkpoint_fusion_features
from state_estimation.state_estimator import HiddenStateEstimator
from predictive.transition_model import load_transition_bundle, predict_transition_probs

# Explicit feature provenance registry: every model input has verified physical units & causality.
STAGE4_FEATURE_SCHEMA: dict[str, dict] = {
    # --- A. Stage 3A/3B Sensor Fusion & Observation Reliability ---
    "thermal_reliability_fused": {"unit": "fraction_0_to_1", "provenance": "Stage3B SNR-weighted source average [t-4..t]", "missing": "NaN_imputed_in_fold"},
    "thermal_median": {"unit": "fraction_0_to_1", "provenance": "Stage3A robust median across valid sources", "missing": "NaN_imputed_in_fold"},
    "thermal_max": {"unit": "fraction_0_to_1", "provenance": "Stage3A max valid thermal reading [t-4..t]", "missing": "NaN_imputed_in_fold"},
    "thermal_spatial_filled": {"unit": "fraction_0_to_1", "provenance": "Stage3A observed or sigma=2 spatial interp", "missing": "finite"},
    "recent_smooth_s4": {"unit": "fraction_0_to_1", "provenance": "Stage3A normalized Gaussian recent thermal sigma=4", "missing": "finite"},
    "hist_smooth_s4": {"unit": "fraction_0_to_1", "provenance": "Stage3A normalized Gaussian hist peak sigma=4", "missing": "finite"},
    "hot_density_s2": {"unit": "fraction_0_to_1", "provenance": "Stage3A local hot-hit density sigma=2", "missing": "finite"},
    "burnout_contrast": {"unit": "fraction_delta", "provenance": "Stage3A hist_smooth_s2 - recent_smooth_s2", "missing": "finite"},
    "hist_peak_thermal": {"unit": "fraction_0_to_1", "provenance": "Stage3A max valid thermal [0..cutoff]", "missing": "NaN_imputed_in_fold"},
    "source_count": {"unit": "count", "provenance": "Stage3A unique active sensors in [t-4..t]", "missing": "0_when_unobserved"},
    "sensor_disagreement": {"unit": "std_fraction", "provenance": "Stage3A cross-source std (0 if <2 sources)", "missing": "0_when_<2_sources"},
    "coverage_flag": {"unit": "binary", "provenance": "Stage3A 1 if cell observed in [t-4..t] else 0", "missing": "0_means_unobserved"},
    "missing_flag": {"unit": "binary", "provenance": "Stage3A 1 - coverage_flag", "missing": "explicit_indicator"},
    "nbr3_obs_frac": {"unit": "fraction_0_to_1", "provenance": "Stage3A 3x3 neighborhood observation coverage", "missing": "finite"},
    "observation_age_capped": {"unit": "steps_0_to_12", "provenance": "Stage3A min(observation_age, 12) preventing cutoff leakage", "missing": "12_when_unobserved"},
    "obs_recency_weight": {"unit": "weight_0_to_1", "provenance": "exp(-0.28 * age) * coverage_flag", "missing": "0_when_unobserved"},
    "observation_reliability": {"unit": "score_0_to_1", "provenance": "Stage3B monotonic reliability heuristic", "missing": "low_spatial_proxy"},
    "observation_uncertainty": {"unit": "score_0_to_1", "provenance": "Stage3B 1 - observation_reliability", "missing": "high_when_unobserved"},
    # --- B. Stage 3C Hidden-State Reconstruction (LOCO OOF on fit cutoffs) ---
    "est_burning_prob": {"unit": "prob_0_to_1", "provenance": "Stage3C HiddenStateEstimator burning prob (OOF on fit)", "missing": "0_on_rock"},
    "est_affected_prob": {"unit": "prob_0_to_1", "provenance": "Stage3C HiddenStateEstimator affected prob (OOF on fit)", "missing": "0_on_rock"},
    "soft_unburned_prob": {"unit": "score_0_to_1", "provenance": "clip(1 - max(0, (est_affected_prob - 0.50)/0.50)) * burnable", "missing": "0_on_rock"},
    "state_uncertainty": {"unit": "score_0_to_1", "provenance": "Stage3C entropy + obs_uncertainty blend", "missing": "finite"},
    # --- C. Environmental, Localized Weather & Terrain Relationships ---
    "elevation_m": {"unit": "meters", "provenance": "Stage2 terrain.csv (ft converted -> m)", "missing": "finite"},
    "slope_deg": {"unit": "degrees", "provenance": "Stage2 central-difference gradient over 100m grid", "missing": "finite"},
    "fuel_density": {"unit": "fraction_0_to_1", "provenance": "Stage2 terrain.csv (-999 cleaned & imputed)", "missing": "flagged_by_fuel_missing_flag"},
    "fuel_moisture": {"unit": "fraction_0_to_1", "provenance": "Stage2 terrain.csv (NaN imputed by land_cover)", "missing": "flagged_by_moisture_missing_flag"},
    "fuel_dryness": {"unit": "index", "provenance": "Stage2 fuel_density * (1 - fuel_moisture)", "missing": "finite"},
    "weather_dryness_index": {"unit": "index", "provenance": "fuel_dryness * temp_factor(T) * humidity_factor(H)", "missing": "finite"},
    "land_cover_code": {"unit": "categorical_0_3", "provenance": "Stage2 rock=0, grass=1, shrub=2, forest=3", "missing": "finite"},
    "burnable": {"unit": "binary", "provenance": "Stage2 land_cover != rock", "missing": "finite"},
    "fuel_missing_flag": {"unit": "binary", "provenance": "Stage2 indicator of cleaned -999 fuel sentinel", "missing": "explicit_indicator"},
    "moisture_missing_flag": {"unit": "binary", "provenance": "Stage2 indicator of imputed missing moisture", "missing": "explicit_indicator"},
    "wind_slope_align": {"unit": "slope_dot_wind", "provenance": "(dz_dr * wind_to_dr + dz_dc * wind_to_dc) * wind_speed_ms", "missing": "finite"},
    "nbr3_fuel_mean": {"unit": "fraction_0_to_1", "provenance": "3x3 neighborhood mean fuel_density", "missing": "finite"},
    "nbr3_moisture_mean": {"unit": "fraction_0_to_1", "provenance": "3x3 neighborhood mean fuel_moisture", "missing": "finite"},
    # --- D. Fire-Front Distance, Wind-Relative Exposure & Causal Transition Spread ---
    "nbr3_burn_max": {"unit": "prob_0_to_1", "provenance": "3x3 max of Stage3 est_burning_prob", "missing": "finite"},
    "nbr5_burn_max": {"unit": "prob_0_to_1", "provenance": "5x5 max of Stage3 est_burning_prob", "missing": "finite"},
    "nbr3_aff_mean": {"unit": "prob_0_to_1", "provenance": "3x3 mean of Stage3 est_affected_prob", "missing": "finite"},
    "upwind_burn_1_3": {"unit": "prob_0_to_1", "provenance": "Max Stage3 est_burning_prob 1-3 cells upwind", "missing": "0_out_of_bounds"},
    "upwind_burn_4_6": {"unit": "prob_0_to_1", "provenance": "Max Stage3 est_burning_prob 4-6 cells upwind", "missing": "0_out_of_bounds"},
    "crosswind_burn_1_2": {"unit": "prob_0_to_1", "provenance": "Max Stage3 est_burning_prob 1-2 cells crosswind", "missing": "0_out_of_bounds"},
    "downwind_burn_1_2": {"unit": "prob_0_to_1", "provenance": "Max Stage3 est_burning_prob 1-2 cells downwind", "missing": "0_out_of_bounds"},
    "wind_shift_flank_risk": {"unit": "score_0_to_1", "provenance": "(wind_shift_deg_6steps / 180) * crosswind_burn_1_2 * soft_unburned_prob", "missing": "0_on_rock"},
    "wind_spread_drive": {"unit": "m_per_s_hazard", "provenance": "wind_speed_ms * exp_burn_spread_3", "missing": "0_on_rock"},
    "dist_burn_front_cells": {"unit": "cells_100m", "provenance": "Euclidean distance to nearest Stage3 burning front (p>=0.20)", "missing": "90_when_no_fire"},
    "wind_cos_burn_front": {"unit": "cosine_-1_to_1", "provenance": "Wind alignment from nearest burning front (+1 downwind, -1 upwind)", "missing": "0_at_fire"},
    "exp_burn_spread_3": {"unit": "score_0_to_1", "provenance": "exp(-0.45 * wind_warped_dist_burn) * soft_unburned_prob", "missing": "0_on_rock"},
    "exp_burn_spread_6": {"unit": "score_0_to_1", "provenance": "exp(-0.28 * wind_warped_dist_burn) * soft_unburned_prob", "missing": "0_on_rock"},
    "dist_aff_front_cells": {"unit": "cells_100m", "provenance": "Euclidean distance to nearest Stage3 affected core (p>=0.55)", "missing": "90_when_no_fire"},
    "exp_aff_spread_3": {"unit": "score_0_to_1", "provenance": "exp(-0.45 * wind_warped_dist_aff) * soft_unburned_prob", "missing": "0_on_rock"},
    "exp_aff_spread_6": {"unit": "score_0_to_1", "provenance": "exp(-0.28 * wind_warped_dist_aff) * soft_unburned_prob", "missing": "0_on_rock"},
    "hist_transition_base_prob": {"unit": "prob_0_to_1", "provenance": "Stage4B transition_model mean 8-nbr ignition susceptibility", "missing": "0_on_rock"},
    "causal_arrival_steps": {"unit": "steps_0_to_25", "provenance": "Dijkstra arrival steps across transition_model edge costs", "missing": "25_far_away"},
    "causal_arrival_hazard_3": {"unit": "score_0_to_1", "provenance": "exp(-0.50*max(0, t_arr-2.5)) * soft_unburned_prob", "missing": "0_on_rock"},
    "causal_arrival_hazard_6": {"unit": "score_0_to_1", "provenance": "exp(-0.40*max(0, t_arr-5.5)) * soft_unburned_prob", "missing": "0_on_rock"},
}

STAGE4_FEATURE_COLS = list(STAGE4_FEATURE_SCHEMA.keys())


def _angular_diff_deg(a: float, b: float) -> float:
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


def _compute_8neighbor_transition_edges(
    terrain: dict,
    wind_step: dict,
    transition_bundle: dict,
) -> list[np.ndarray]:
    """Computes pairwise ignition probabilities p(src -> dst) on all 8 grid offsets."""
    elev = terrain["elev"].astype(np.float32)
    fuel = terrain["fuel"].astype(np.float32)
    moist = terrain["moist"].astype(np.float32)
    m_flag = terrain["moisture_missing_mask"].astype(np.float32)
    burnable = terrain["burnable"].astype(bool)

    rad = np.radians(float(wind_step["wind_from_deg"]))
    w_dr = -np.cos(rad)
    w_dc = -np.sin(rad)
    spd = float(wind_step["speed_ms"])

    est = transition_bundle["estimator"]
    use_fast_lr = (
        transition_bundle.get("selected_algorithm") == "logistic_regression"
        and transition_bundle.get("calibration_method") == "uncalibrated"
        and hasattr(est, "named_steps")
    )
    if use_fast_lr:
        sc = est.named_steps["sc"]
        clf = est.named_steps["clf"]
        coef = clf.coef_[0] / np.maximum(sc.scale_, 1e-8)
        b0 = float(clf.intercept_[0] - np.sum(coef * sc.mean_))
        c_fuel, c_moist, c_mflag, c_slp, c_wind, c_dist = [float(x) for x in coef]

    edges = []
    for dr, dc, dist in NEIGHBORS:
        sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
        sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
        dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
        dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)

        d_elev = elev[dr0:dr1, dc0:dc1] - elev[sr0:sr1, sc0:sc1]
        slp = np.degrees(np.arctan(d_elev / dist))
        w_proj = spd * ((dr * w_dr + dc * w_dc) / (dist / 100.0))

        if use_fast_lr:
            logit = (
                b0
                + c_fuel * fuel[dr0:dr1, dc0:dc1]
                + c_moist * moist[dr0:dr1, dc0:dc1]
                + c_mflag * m_flag[dr0:dr1, dc0:dc1]
                + c_slp * slp
                + c_wind * w_proj
                + c_dist * dist
            )
            p = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
        else:
            sub = pd.DataFrame({
                "fuel_density": fuel[dr0:dr1, dc0:dc1].ravel(),
                "moisture": moist[dr0:dr1, dc0:dc1].ravel(),
                "moisture_missing": m_flag[dr0:dr1, dc0:dc1].ravel(),
                "slope_deg": slp.ravel(),
                "wind_toward_target_ms": np.full(slp.size, w_proj, dtype=np.float32),
                "distance_m": np.full(slp.size, dist, dtype=np.float32),
            })
            p = predict_transition_probs(transition_bundle, sub).reshape(slp.shape)

        p = np.where(burnable[dr0:dr1, dc0:dc1], np.clip(p, 0.0, 0.99), 0.0).astype(np.float32)
        edges.append(p)
    return edges


def _compute_dijkstra_arrival(
    p_burn0: np.ndarray,
    burnable: np.ndarray,
    edge_probs: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Computes mean neighbor transition susceptibility and causal Dijkstra expected arrival steps."""
    susc_sum = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    susc_cnt = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    for ni, (dr, dc, _) in enumerate(NEIGHBORS):
        dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
        dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)
        susc_sum[dr0:dr1, dc0:dc1] += edge_probs[ni]
        susc_cnt[dr0:dr1, dc0:dc1] += 1.0
    base_susc = np.where(burnable, susc_sum / np.maximum(susc_cnt, 1.0), 0.0).astype(np.float32)

    arr_time = np.full((N_ROWS, N_COLS), 25.0, dtype=np.float32)
    seed_mask = burnable & (p_burn0 >= 0.20)
    pq: list[tuple[float, int, int]] = []
    for r, c in np.argwhere(seed_mask):
        t0 = float(1.2 * np.clip(1.0 - p_burn0[r, c] / 0.45, 0.0, 1.0))
        arr_time[r, c] = t0
        heapq.heappush(pq, (t0, int(r), int(c)))

    if not pq:
        return base_susc, arr_time

    edge_cost_maps = []
    for ni, (dr, dc, _) in enumerate(NEIGHBORS):
        full_c = np.full((N_ROWS, N_COLS), 25.0, dtype=np.float32)
        dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
        dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)
        full_c[dr0:dr1, dc0:dc1] = np.clip(0.80 / np.maximum(edge_probs[ni], 0.05), 1.0, 14.0)
        edge_cost_maps.append(full_c)

    while pq:
        cur_t, sr, sc = heapq.heappop(pq)
        if cur_t > arr_time[sr, sc] or cur_t >= 20.0:
            continue
        for ni, (dr, dc, _) in enumerate(NEIGHBORS):
            tr, tc = sr + dr, sc + dc
            if not (0 <= tr < N_ROWS and 0 <= tc < N_COLS) or not burnable[tr, tc]:
                continue
            nt = cur_t + float(edge_cost_maps[ni][tr, tc])
            if nt < arr_time[tr, tc] and nt <= 24.0:
                arr_time[tr, tc] = nt
                heapq.heappush(pq, (nt, tr, tc))

    return base_susc, arr_time


def _wind_front_features(
    front_mask: np.ndarray,
    soft_unb: np.ndarray,
    w_dr: float,
    w_dc: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes Euclidean distance, wind alignment cosine, and 30m/60m exponential spread scores."""
    if not np.any(front_mask):
        z = np.zeros(N_ROWS * N_COLS, dtype=np.float32)
        return np.full(N_ROWS * N_COLS, 90.0, dtype=np.float32), z, z, z

    dist, idx = distance_transform_edt(~front_mask, return_indices=True)
    rr, cc = np.mgrid[0:N_ROWS, 0:N_COLS]
    dr = rr - idx[0]
    dc = cc - idx[1]
    if abs(w_dr) < 1e-6 and abs(w_dc) < 1e-6:
        cos_w = np.zeros_like(dist, dtype=np.float32)
    else:
        cos_w = np.where(dist > 0.0, (dr * w_dr + dc * w_dc) / np.maximum(dist, 1.0), 0.0).astype(np.float32)
    eff_dist = dist / np.clip(1.0 + 0.55 * cos_w, 0.35, 1.65)
    exp3 = (np.exp(-0.45 * eff_dist).ravel() * soft_unb).astype(np.float32)
    exp6 = (np.exp(-0.28 * eff_dist).ravel() * soft_unb).astype(np.float32)
    return dist.ravel().astype(np.float32), cos_w.ravel(), exp3, exp6


def _sample_shifted_grid(grid: np.ndarray, d_row: float, d_col: float) -> np.ndarray:
    rr, cc = np.mgrid[0:N_ROWS, 0:N_COLS].astype(np.float32)
    coords = np.array([rr + d_row, cc + d_col], dtype=np.float32)
    return map_coordinates(grid.astype(np.float32), coords, order=1, mode="constant", cval=0.0).astype(np.float32)


def build_stage4_checkpoint_features(
    tp_clean: pd.DataFrame,
    wp_clean: pd.DataFrame,
    terrain: dict,
    state_estimator: HiddenStateEstimator,
    transition_bundle: dict | None,
    scenario_id: str,
    cutoff_step: int,
) -> pd.DataFrame:
    """Builds the strictly causal 4,096-cell Stage 4 feature table for one (scenario_id, cutoff_step)."""
    # 1. Stage 3A/3B causal thermal fusion + reliability (available_step <= cutoff & event_step <= cutoff)
    fused = build_checkpoint_fusion_features(tp_clean, scenario_id=scenario_id, cutoff_step=cutoff_step, terrain=terrain)
    fused = compute_cell_reliability(fused, source_weights=state_estimator.source_weights)

    # 2. Stage 3C hidden state reconstruction
    s3_pred = state_estimator.predict(fused)
    p_burn0 = s3_pred["est_burning_prob"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS)
    p_aff0 = s3_pred["est_affected_prob"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS)
    state_unc = s3_pred["state_uncertainty"].to_numpy(dtype=np.float32)

    cov_arr = fused["coverage_flag"].to_numpy(dtype=np.float32)
    raw_age = fused["observation_age"].to_numpy(dtype=np.float32)
    obs_age_capped = np.where(cov_arr > 0.5, np.minimum(raw_age, 12.0), 12.0).astype(np.float32)
    obs_recency = np.where(cov_arr > 0.5, np.exp(-0.28 * np.clip(raw_age, 0.0, 12.0)), 0.0).astype(np.float32)

    # 3. Causal weather & wind shift features (available_step <= cutoff_step & event_step <= cutoff_step)
    if len(wp_clean) > 0:
        wp_avail = wp_clean[
            (wp_clean["scenario_id"] == scenario_id)
            & (wp_clean["available_step"] <= cutoff_step)
            & (wp_clean["event_step"] <= cutoff_step)
            & wp_clean["speed_ms"].notna()
            & wp_clean["wind_from_deg"].notna()
        ]
    else:
        wp_avail = wp_clean
    weather_missing_flag = int(len(wp_avail) == 0)
    burnable = terrain["burnable"].astype(bool)
    elev = terrain["elev"].astype(np.float32)
    fuel = terrain["fuel"].astype(np.float32)
    moist = terrain["moist"].astype(np.float32)
    dz_dr = terrain["dz_dr"].astype(np.float32)
    dz_dc = terrain["dz_dc"].astype(np.float32)

    nbr3_fuel = uniform_filter(fuel, size=3, mode="nearest").ravel().astype(np.float32)
    nbr3_moist = uniform_filter(moist, size=3, mode="nearest").ravel().astype(np.float32)
    fuel_dry = terrain["fuel_dryness"].ravel().astype(np.float32)

    if weather_missing_flag == 1:
        # No causal weather packets exist: do not inject arbitrary wind direction or temp/humidity!
        w_spd = 0.0
        w_deg = 0.0
        w_dr = 0.0
        w_dc = 0.0
        w_shift_deg = 0.0
        temp_c = float("nan")
        hum_pct = float("nan")
        w_now = {"step": cutoff_step, "speed_ms": 0.0, "wind_from_deg": 0.0, "temp_c": float("nan"), "humidity_pct": float("nan"), "n_packets": 0}
        wind_slope_align = np.zeros(N_ROWS * N_COLS, dtype=np.float32)
        weather_dryness_idx = fuel_dry.copy()
    else:
        w_traj = reconstruct_causal_wind(wp_avail, cutoff_step=cutoff_step, max_step=cutoff_step)
        w_now = w_traj[cutoff_step]
        w_prev6 = w_traj[max(0, cutoff_step - 6)]

        w_spd = float(w_now["speed_ms"])
        w_deg = float(w_now["wind_from_deg"])
        w_rad = np.radians(w_deg)
        w_dr = float(-np.cos(w_rad))
        w_dc = float(-np.sin(w_rad))
        w_shift_deg = _angular_diff_deg(w_deg, float(w_prev6["wind_from_deg"]))
        temp_c = float(w_now["temp_c"])
        hum_pct = float(w_now["humidity_pct"])

        wind_slope_align = ((dz_dr * w_dr + dz_dc * w_dc) * w_spd).ravel().astype(np.float32)
        weather_dryness_idx = (
            fuel_dry
            * float(np.clip(1.0 + 0.025 * (temp_c - 25.0), 0.5, 1.85))
            * float(np.clip(1.35 - 0.012 * hum_pct, 0.35, 1.45))
        ).astype(np.float32)

    # 5. Soft unburned frontier + upwind exposure + wind-warped Euclidean distance to fire fronts
    soft_unb = np.where(
        burnable.ravel(),
        np.clip(1.0 - np.maximum(0.0, (p_aff0.ravel() - 0.50) / 0.50), 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    nbr3_b_max = maximum_filter(p_burn0, size=3, mode="constant").ravel().astype(np.float32)
    nbr5_b_max = maximum_filter(p_burn0, size=5, mode="constant").ravel().astype(np.float32)
    nbr3_a_mean = uniform_filter(p_aff0, size=3, mode="constant").ravel().astype(np.float32)

    if weather_missing_flag == 1:
        zero_g = np.zeros(N_ROWS * N_COLS, dtype=np.float32)
        upwind_b_13 = zero_g.copy()
        upwind_b_46 = zero_g.copy()
        cross_b_12 = zero_g.copy()
        down_b_12 = zero_g.copy()
    else:
        upwind_b_13 = np.maximum.reduce([
            _sample_shifted_grid(p_burn0, -1.0 * w_dr, -1.0 * w_dc),
            _sample_shifted_grid(p_burn0, -2.0 * w_dr, -2.0 * w_dc),
            _sample_shifted_grid(p_burn0, -3.0 * w_dr, -3.0 * w_dc),
        ]).ravel().astype(np.float32)
        upwind_b_46 = np.maximum.reduce([
            _sample_shifted_grid(p_burn0, -4.0 * w_dr, -4.0 * w_dc),
            _sample_shifted_grid(p_burn0, -5.0 * w_dr, -5.0 * w_dc),
            _sample_shifted_grid(p_burn0, -6.0 * w_dr, -6.0 * w_dc),
        ]).ravel().astype(np.float32)
        cross_dr, cross_dc = -w_dc, w_dr
        cross_b_12 = np.maximum.reduce([
            _sample_shifted_grid(p_burn0, 1.0 * cross_dr, 1.0 * cross_dc),
            _sample_shifted_grid(p_burn0, -1.0 * cross_dr, -1.0 * cross_dc),
            _sample_shifted_grid(p_burn0, 2.0 * cross_dr, 2.0 * cross_dc),
            _sample_shifted_grid(p_burn0, -2.0 * cross_dr, -2.0 * cross_dc),
        ]).ravel().astype(np.float32)
        down_b_12 = np.maximum(
            _sample_shifted_grid(p_burn0, 1.0 * w_dr, 1.0 * w_dc),
            _sample_shifted_grid(p_burn0, 2.0 * w_dr, 2.0 * w_dc),
        ).ravel().astype(np.float32)

    dist_b, cos_b, exp_b3, exp_b6 = _wind_front_features(burnable & (p_burn0 >= 0.20), soft_unb, w_dr, w_dc)
    dist_a, _, exp_a3, exp_a6 = _wind_front_features(burnable & (p_aff0 >= 0.55), soft_unb, w_dr, w_dc)

    wind_shift_flank = ((w_shift_deg / 180.0) * cross_b_12 * soft_unb).astype(np.float32)
    wind_drive = (w_spd * exp_b3).astype(np.float32)

    # 6. Historical transition model mean-field susceptibility & Dijkstra arrival hazard
    tb = transition_bundle if transition_bundle is not None else load_transition_bundle()
    edge_probs = _compute_8neighbor_transition_edges(terrain, w_now, tb)
    base_susc, arr_steps = _compute_dijkstra_arrival(p_burn0, burnable, edge_probs)
    arr_flat = arr_steps.ravel()
    arr_haz3 = np.where(burnable.ravel(), np.exp(-0.50 * np.maximum(0.0, arr_flat - 2.5)) * soft_unb, 0.0).astype(np.float32)
    arr_haz6 = np.where(burnable.ravel(), np.exp(-0.40 * np.maximum(0.0, arr_flat - 5.5)) * soft_unb, 0.0).astype(np.float32)

    out = fused.copy()
    out["observation_age_capped"] = obs_age_capped
    out["obs_recency_weight"] = obs_recency
    out["est_burning_prob"] = p_burn0.ravel()
    out["est_affected_prob"] = p_aff0.ravel()
    out["soft_unburned_prob"] = soft_unb
    out["state_uncertainty"] = state_unc
    out["elevation_m"] = elev.ravel()
    out["fuel_dryness"] = fuel_dry
    out["weather_dryness_index"] = weather_dryness_idx
    out["fuel_missing_flag"] = terrain["fuel_missing_mask"].ravel().astype(np.int8)
    out["moisture_missing_flag"] = terrain["moisture_missing_mask"].ravel().astype(np.int8)
    out["wind_slope_align"] = wind_slope_align
    out["nbr3_fuel_mean"] = nbr3_fuel
    out["nbr3_moisture_mean"] = nbr3_moist
    out["nbr3_burn_max"] = nbr3_b_max
    out["nbr5_burn_max"] = nbr5_b_max
    out["nbr3_aff_mean"] = nbr3_a_mean
    out["upwind_burn_1_3"] = upwind_b_13
    out["upwind_burn_4_6"] = upwind_b_46
    out["crosswind_burn_1_2"] = cross_b_12
    out["downwind_burn_1_2"] = down_b_12
    out["wind_shift_flank_risk"] = wind_shift_flank
    out["wind_spread_drive"] = wind_drive
    out["dist_burn_front_cells"] = dist_b
    out["wind_cos_burn_front"] = cos_b
    out["exp_burn_spread_3"] = exp_b3
    out["exp_burn_spread_6"] = exp_b6
    out["dist_aff_front_cells"] = dist_a
    out["exp_aff_spread_3"] = exp_a3
    out["exp_aff_spread_6"] = exp_a6
    out["hist_transition_base_prob"] = base_susc.ravel()
    out["causal_arrival_steps"] = arr_flat
    out["causal_arrival_hazard_3"] = arr_haz3
    out["causal_arrival_hazard_6"] = np.maximum(arr_haz6, arr_haz3).astype(np.float32)

    # Diagnostic causal meteorology columns kept on frame (excluded from ML features to prevent 3-checkpoint leakage)
    out["wind_speed_ms"] = np.float32(w_spd)
    out["wind_from_deg"] = np.float32(w_deg)
    out["wind_to_dr"] = np.float32(w_dr)
    out["wind_to_dc"] = np.float32(w_dc)
    out["wind_shift_deg_6steps"] = np.float32(w_shift_deg)
    out["temp_c"] = np.float32(temp_c)
    out["humidity_pct"] = np.float32(hum_pct)
    out["weather_missing_flag"] = np.int8(weather_missing_flag)
    return out


def compute_causal_loco_state_features(
    tp_clean: pd.DataFrame,
    wp_clean: pd.DataFrame,
    terrain: dict,
    cal_truth: pd.DataFrame,
    transition_bundle: dict,
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
) -> pd.DataFrame:
    """Computes Leave-One-Checkpoint-Out Stage 3 hidden-state & Stage 4 features on CAL01 fit_cutoffs."""
    frames = []
    for cs in fit_cutoffs:
        other_cuts = tuple(c for c in fit_cutoffs if c != cs)
        sw_sub = calibrate_source_reliability(tp_clean, cal_truth, fit_cutoffs=other_cuts)

        tr_frames = []
        for ocs in other_cuts:
            f_sub = build_checkpoint_fusion_features(tp_clean, "CAL01", ocs, terrain=terrain)
            f_sub = compute_cell_reliability(f_sub, source_weights=sw_sub)
            tr_frames.append(f_sub)
        tr_df = pd.concat(tr_frames, ignore_index=True).merge(
            cal_truth, on=["scenario_id", "cutoff_step", "cell_id"], how="inner"
        )
        est_sub = HiddenStateEstimator(source_weights=sw_sub).fit(tr_df)

        f_cs = build_stage4_checkpoint_features(
            tp_clean=tp_clean,
            wp_clean=wp_clean,
            terrain=terrain,
            state_estimator=est_sub,
            transition_bundle=transition_bundle,
            scenario_id="CAL01",
            cutoff_step=cs,
        )
        frames.append(f_cs)

    return pd.concat(frames, ignore_index=True)
