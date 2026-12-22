"""Stage 3A: Checkpoint-Aware Multi-Source Thermal Sensor Fusion.

Strictly enforces causal eligibility (available_step <= cutoff_step AND event_step <= cutoff_step),
groups observations by cell and source across all 4,096 grid cells, computes disagreement &
recency metrics, and derives spatial neighbor context so unobserved gaps never silently assume 0 fire.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, uniform_filter

sys.path.append(str(Path(__file__).resolve().parent.parent))
from core.blackout_pipeline import N_COLS, N_ROWS

ALL_SOURCES = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A")
EXPECTED_CELL_IDS = [f"C{i:04d}" for i in range(N_ROWS * N_COLS)]


def filter_causal_packets(
    tp_clean: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
) -> pd.DataFrame:
    """Returns ONLY valid thermal packets observable at or before cutoff_step."""
    if len(tp_clean) == 0:
        return pd.DataFrame(columns=["scenario_id", "packet_id", "source_id", "cell_id", "event_step", "available_step", "val", "quality_hint"])
    mask = (
        (tp_clean["scenario_id"] == scenario_id)
        & (tp_clean["available_step"] <= cutoff_step)
        & (tp_clean["event_step"] <= cutoff_step)
        & tp_clean["val"].notna()
    )
    return tp_clean.loc[mask].copy()


def build_checkpoint_fusion_features(
    tp_clean: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    recent_window_steps: int = 4,
    terrain: dict | None = None,
) -> pd.DataFrame:
    """Builds exact 4,096-cell sensor-fusion & spatial-context feature matrix at cutoff_step.

    Note on unobserved cells:
      Cells with no observations in the recent window get missing_flag=1, coverage_flag=0,
      and observation_age=-1 (not zero!). Spatial 3x3 and 5x5 neighborhood fused thermal
      averages propagate neighboring fire evidence into missing-coverage blind spots.
    """
    n_cells = N_ROWS * N_COLS
    avail = filter_causal_packets(tp_clean, scenario_id, cutoff_step)
    avail["cell_idx"] = avail["cell_id"].str[1:].astype(np.int32)
    avail["age"] = (cutoff_step - avail["event_step"]).astype(np.float32)

    # 1. Cumulative history features over all steps [0..cutoff_step] (key for affected_now!)
    hist_peak = np.full(n_cells, np.nan, dtype=np.float32)
    hist_mean = np.full(n_cells, np.nan, dtype=np.float32)
    hist_count = np.zeros(n_cells, dtype=np.float32)
    if len(avail) > 0:
        hg = avail.groupby("cell_idx")["val"].agg(["max", "mean", "count"])
        h_idx = hg.index.to_numpy(dtype=np.int32)
        hist_peak[h_idx] = hg["max"].to_numpy(dtype=np.float32)
        hist_mean[h_idx] = hg["mean"].to_numpy(dtype=np.float32)
        hist_count[h_idx] = hg["count"].to_numpy(dtype=np.float32)

    # 2. Recent window [cutoff_step - recent_window_steps .. cutoff_step] for active state
    recent = avail.loc[avail["event_step"] >= max(0, cutoff_step - recent_window_steps)].copy()

    thermal_mean = np.full(n_cells, np.nan, dtype=np.float32)
    thermal_median = np.full(n_cells, np.nan, dtype=np.float32)
    thermal_max = np.full(n_cells, np.nan, dtype=np.float32)
    thermal_min = np.full(n_cells, np.nan, dtype=np.float32)
    thermal_range = np.zeros(n_cells, dtype=np.float32)
    thermal_std = np.zeros(n_cells, dtype=np.float32)
    thermal_qweighted = np.full(n_cells, np.nan, dtype=np.float32)
    source_count = np.zeros(n_cells, dtype=np.int32)
    packet_count = np.zeros(n_cells, dtype=np.int32)
    quality_mean = np.full(n_cells, np.nan, dtype=np.float32)
    observation_age = np.full(n_cells, float(cutoff_step + 1), dtype=np.float32)
    coverage_flag = np.zeros(n_cells, dtype=np.int8)

    per_src_vals = {s: np.full(n_cells, np.nan, dtype=np.float32) for s in ALL_SOURCES}

    if len(recent) > 0:
        # Collapse by (cell_idx, source_id) taking most recent weighted reading per source
        recent["recency_w"] = np.exp(-0.45 * recent["age"].to_numpy(dtype=np.float32))
        recent["qw"] = np.clip(recent["quality_hint"].to_numpy(dtype=np.float32), 0.1, 1.0) * recent["recency_w"]
        recent["wv"] = recent["val"].to_numpy(dtype=np.float32) * recent["qw"].to_numpy(dtype=np.float32)

        # Latest reading per source for explicit cross-source disagreement (DRONE_A vs DRONE_B vs SAT_A vs GROUND_A)
        by_cs = (
            recent.sort_values(["event_step", "available_step"])
            .groupby(["cell_idx", "source_id"], as_index=False)
            .agg(
                src_val=("val", "last"),
                src_q=("quality_hint", "last"),
                src_age=("age", "last"),
                src_wv=("wv", "sum"),
                src_w=("qw", "sum"),
            )
        )
        by_cs["src_qval"] = (by_cs["src_wv"] / np.maximum(by_cs["src_w"], 1e-6)).astype(np.float32)

        for s in ALL_SOURCES:
            sub = by_cs[by_cs["source_id"] == s]
            if len(sub):
                per_src_vals[s][sub["cell_idx"].to_numpy(dtype=np.int32)] = sub["src_val"].to_numpy(dtype=np.float32)

        # Aggregate across contributing sources per cell
        cg = by_cs.groupby("cell_idx").agg(
            t_mean=("src_val", "mean"),
            t_med=("src_val", "median"),
            t_max=("src_val", "max"),
            t_min=("src_val", "min"),
            t_std=("src_val", "std"),
            src_n=("source_id", "nunique"),
            q_mean=("src_q", "mean"),
            min_age=("src_age", "min"),
            sum_wv=("src_wv", "sum"),
            sum_w=("src_w", "sum"),
        )
        pkt_cnt = recent.groupby("cell_idx")["packet_id"].count()

        cidx = cg.index.to_numpy(dtype=np.int32)
        thermal_mean[cidx] = cg["t_mean"].to_numpy(dtype=np.float32)
        thermal_median[cidx] = cg["t_med"].to_numpy(dtype=np.float32)
        thermal_max[cidx] = cg["t_max"].to_numpy(dtype=np.float32)
        thermal_min[cidx] = cg["t_min"].to_numpy(dtype=np.float32)
        thermal_range[cidx] = (cg["t_max"] - cg["t_min"]).to_numpy(dtype=np.float32)
        thermal_std[cidx] = cg["t_std"].fillna(0.0).to_numpy(dtype=np.float32)
        thermal_qweighted[cidx] = (cg["sum_wv"] / np.maximum(cg["sum_w"], 1e-6)).to_numpy(dtype=np.float32)
        source_count[cidx] = cg["src_n"].to_numpy(dtype=np.int32)
        packet_count[pkt_cnt.index.to_numpy(dtype=np.int32)] = pkt_cnt.to_numpy(dtype=np.int32)
        quality_mean[cidx] = cg["q_mean"].to_numpy(dtype=np.float32)
        observation_age[cidx] = cg["min_age"].to_numpy(dtype=np.float32)
        coverage_flag[cidx] = 1

    missing_flag = (1 - coverage_flag).astype(np.int8)
    sensor_disagreement = np.where(source_count >= 2, thermal_std, 0.0).astype(np.float32)
    conflict_flag = ((source_count >= 2) & (thermal_range > 0.35)).astype(np.int8)

    # Spatial neighborhood interpolation over observed cells so unobserved holes inherit surrounding signal
    # Masked normalized convolution: sum(observed * val) / sum(observed)
    obs_f = coverage_flag.reshape(N_ROWS, N_COLS).astype(np.float32)
    val_zero = np.nan_to_num(thermal_qweighted, nan=0.0).reshape(N_ROWS, N_COLS)
    hist_obs_f = (hist_count > 0).reshape(N_ROWS, N_COLS).astype(np.float32)
    hist_zero = np.nan_to_num(hist_peak, nan=0.0).reshape(N_ROWS, N_COLS)

    nbr3_obs = uniform_filter(obs_f, size=3, mode="constant") * 9.0
    nbr3_mean = (uniform_filter(obs_f * val_zero, size=3, mode="constant") * 9.0) / np.maximum(nbr3_obs, 1e-6)
    nbr5_obs = uniform_filter(obs_f, size=5, mode="constant") * 25.0
    nbr5_mean = (uniform_filter(obs_f * val_zero, size=5, mode="constant") * 25.0) / np.maximum(nbr5_obs, 1e-6)

    nbr3_hist_obs = uniform_filter(hist_obs_f, size=3, mode="constant") * 9.0
    nbr3_hist_peak = (uniform_filter(hist_obs_f * hist_zero, size=3, mode="constant") * 9.0) / np.maximum(nbr3_hist_obs, 1e-6)

    # Multi-scale Gaussian normalized convolution (propagates sparse sensor hits into blackout gaps!)
    def _gauss_interp(mask_f: np.ndarray, val_f: np.ndarray, sigma: float, prior: float) -> np.ndarray:
        num = gaussian_filter(mask_f * val_f, sigma=sigma, mode="constant")
        den = gaussian_filter(mask_f, sigma=sigma, mode="constant")
        return np.where(den > 1e-3, num / np.maximum(den, 1e-6), prior).astype(np.float32)

    recent_smooth_s2 = _gauss_interp(obs_f, val_zero, 2.0, 0.20)
    recent_smooth_s4 = _gauss_interp(obs_f, val_zero, 4.0, 0.20)
    hist_smooth_s2 = _gauss_interp(hist_obs_f, hist_zero, 2.0, 0.20)
    hist_smooth_s4 = _gauss_interp(hist_obs_f, hist_zero, 4.0, 0.20)
    # Time-invariant active-ring signature: high recent heat AND high hot-sensor fraction locally!
    hot_hit_f = ((val_zero > 0.55) & (obs_f > 0.5)).astype(np.float32)
    hot_density_s2 = _gauss_interp(obs_f, hot_hit_f, 2.0, 0.0)
    hot_density_s4 = _gauss_interp(obs_f, hot_hit_f, 4.0, 0.0)
    # Burnout contrast: high historical heat minus cooling recent heat -> marks burned-out interior!
    burnout_contrast = np.clip(hist_smooth_s2 - recent_smooth_s2, -1.0, 1.0)

    # Spatial fallback fill ONLY as explicit spatial estimate (missing_flag stays 1!)
    spatial_fill_val = np.where(
        coverage_flag.reshape(N_ROWS, N_COLS) == 1,
        val_zero,
        recent_smooth_s2,
    ).ravel()
    spatial_fill_hist = np.where(
        (hist_count > 0).reshape(N_ROWS, N_COLS),
        hist_zero,
        hist_smooth_s2,
    ).ravel()

    # Radial distance from initial ignition cell C2015 (row=31, col=31)
    rr_g, cc_g = np.mgrid[0:N_ROWS, 0:N_COLS]
    dist_c2015_cells = np.hypot(rr_g - 31.0, cc_g - 31.0).ravel().astype(np.float32)

    df = pd.DataFrame({
        "scenario_id": scenario_id,
        "cutoff_step": int(cutoff_step),
        "cell_id": EXPECTED_CELL_IDS,
        "row": rr_g.ravel().astype(np.int32),
        "col": cc_g.ravel().astype(np.int32),
        "thermal_mean": thermal_mean,
        "thermal_median": thermal_median,
        "thermal_max": thermal_max,
        "thermal_min": thermal_min,
        "thermal_range": thermal_range,
        "thermal_std": thermal_std,
        "thermal_quality_weighted": thermal_qweighted,
        "thermal_spatial_filled": spatial_fill_val.astype(np.float32),
        "recent_smooth_s2": recent_smooth_s2.ravel(),
        "recent_smooth_s4": recent_smooth_s4.ravel(),
        "hist_smooth_s2": hist_smooth_s2.ravel(),
        "hist_smooth_s4": hist_smooth_s4.ravel(),
        "hot_density_s2": hot_density_s2.ravel(),
        "hot_density_s4": hot_density_s4.ravel(),
        "burnout_contrast": burnout_contrast.ravel(),
        "hist_peak_thermal": hist_peak,
        "hist_mean_thermal": hist_mean,
        "hist_spatial_filled": spatial_fill_hist.astype(np.float32),
        "hist_obs_count": hist_count,
        "source_count": source_count,
        "packet_count": packet_count,
        "quality_mean": quality_mean,
        "observation_age": observation_age,
        "sensor_disagreement": sensor_disagreement,
        "conflict_flag": conflict_flag,
        "coverage_flag": coverage_flag,
        "missing_flag": missing_flag,
        "nbr3_thermal_mean": nbr3_mean.ravel().astype(np.float32),
        "nbr5_thermal_mean": nbr5_mean.ravel().astype(np.float32),
        "nbr3_hist_peak": nbr3_hist_peak.ravel().astype(np.float32),
        "nbr3_obs_frac": (nbr3_obs / 9.0).ravel().astype(np.float32),
        "dist_c2015_cells": dist_c2015_cells,
        "drone_a_val": per_src_vals["DRONE_A"],
        "drone_b_val": per_src_vals["DRONE_B"],
        "sat_a_val": per_src_vals["SAT_A"],
        "ground_a_val": per_src_vals["GROUND_A"],
    })

    if terrain is not None:
        df["fuel_density"] = terrain["fuel"].ravel().astype(np.float32)
        df["fuel_moisture"] = terrain["moist"].ravel().astype(np.float32)
        df["elevation"] = terrain["elev"].ravel().astype(np.float32)
        df["slope_deg"] = terrain["slope_deg"].ravel().astype(np.float32)
        df["land_cover_code"] = terrain["land_cover_code"].ravel().astype(np.int8)
        df["burnable"] = terrain["burnable"].ravel().astype(np.int8)

    return df
