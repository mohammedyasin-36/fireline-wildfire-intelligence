"""Stage 3B: Source Reliability & Cell-Level Observation Reliability Scoring.

Evaluates multi-source sensor disagreements (e.g. DRONE_A=0.85, DRONE_B=0.22, SAT_A=0.79),
calibrates empirical per-source separation weights strictly on CAL01 fit cutoffs [18, 30, 42],
and assigns every cell an observation_reliability score in [0, 1] plus an uncertainty score.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from state_estimation.sensor_fusion import ALL_SOURCES


def calibrate_source_reliability(
    tp_clean: pd.DataFrame,
    cal_truth: pd.DataFrame,
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
) -> dict[str, dict]:
    """Empirically measures per-source signal-to-noise ratio (SNR), bias, and latency
    using ONLY CAL01 fit_cutoffs ([18, 30, 42]) so holdout checkpoints remain untouched.
    """
    cal = tp_clean[(tp_clean["scenario_id"] == "CAL01") & tp_clean["val"].notna()].copy()
    truth_fit = cal_truth[cal_truth["cutoff_step"].isin(fit_cutoffs)]
    matched = cal.merge(
        truth_fit,
        left_on=["scenario_id", "event_step", "cell_id"],
        right_on=["scenario_id", "cutoff_step", "cell_id"],
        how="inner",
    )

    rel_stats: dict[str, dict] = {}
    snr_raw = {}
    for src in ALL_SOURCES:
        g = matched[matched["source_id"] == src]
        if len(g) == 0:
            rel_stats[src] = {"weight": 0.25, "snr": 1.0, "n_fit": 0}
            snr_raw[src] = 1.0
            continue
        burn_v = g.loc[g["burning_now"] == 1, "val"]
        unb_v = g.loc[g["affected_now"] == 0, "val"]
        b_mean = float(burn_v.mean()) if len(burn_v) else 0.75
        u_mean = float(unb_v.mean()) if len(unb_v) else 0.20
        u_std = float(max(unb_v.std() if len(unb_v) > 1 else 0.2, 0.08))
        snr = max(0.1, (b_mean - u_mean) / u_std)
        snr_raw[src] = snr
        lat = (g["available_step"] - g["event_step"]).to_numpy(dtype=np.float32)
        rel_stats[src] = {
            "n_fit": int(len(g)),
            "burn_mean": round(b_mean, 4),
            "unburn_mean": round(u_mean, 4),
            "snr": round(snr, 4),
            "mean_quality_hint": round(float(g["quality_hint"].mean()), 4),
            "mean_latency_steps": round(float(lat.mean()), 2),
        }

    total_snr = sum(snr_raw.values()) or 1.0
    for src in ALL_SOURCES:
        rel_stats[src]["weight"] = round(float(snr_raw[src] / total_snr), 4)
    return rel_stats


def compute_cell_reliability(
    fused_df: pd.DataFrame,
    source_weights: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Appends reliability-fused thermal estimate, observation_reliability, and uncertainty to fused_df."""
    df = fused_df.copy()
    weights = (
        {s: float(source_weights[s]["weight"]) for s in ALL_SOURCES}
        if source_weights
        else {s: 0.25 for s in ALL_SOURCES}
    )

    # Compute source-reliability-weighted estimate across available per-source latest readings
    src_cols = {
        "DRONE_A": "drone_a_val",
        "DRONE_B": "drone_b_val",
        "SAT_A": "sat_a_val",
        "GROUND_A": "ground_a_val",
    }
    w_sum = np.zeros(len(df), dtype=np.float32)
    wv_sum = np.zeros(len(df), dtype=np.float32)
    for src, col in src_cols.items():
        vals = df[col].to_numpy(dtype=np.float32)
        present = ~np.isnan(vals)
        w = weights.get(src, 0.25)
        wv_sum[present] += w * vals[present]
        w_sum[present] += w

    rel_fused = np.where(w_sum > 0, wv_sum / np.maximum(w_sum, 1e-6), np.nan).astype(np.float32)
    # Blend robust median with reliability-weighted value when >=3 conflicting sources exist
    med = df["thermal_median"].to_numpy(dtype=np.float32)
    disag = df["sensor_disagreement"].to_numpy(dtype=np.float32)
    src_n = df["source_count"].to_numpy(dtype=np.float32)
    q_mean = np.nan_to_num(df["quality_mean"].to_numpy(dtype=np.float32), nan=0.0)
    age = df["observation_age"].to_numpy(dtype=np.float32)
    cov = df["coverage_flag"].to_numpy(dtype=np.float32)

    robust_fused = np.where(
        (src_n >= 3) & (disag > 0.20) & (~np.isnan(med)),
        0.60 * med + 0.40 * np.nan_to_num(rel_fused, nan=0.0),
        rel_fused,
    ).astype(np.float32)

    # Cell observation reliability in [0, 1]:
    #   + rises with multi-source corroboration (src_n / 3) and quality_mean
    #   - decays with observation_age and cross-source disagreement
    #   = 0.05..0.15 (spatial neighbor only, never high!) when cell itself is unobserved
    src_factor = np.clip(src_n / 3.0, 0.0, 1.0)
    age_factor = np.exp(-0.28 * np.clip(age, 0.0, 12.0))
    disag_penalty = np.exp(-2.4 * np.clip(disag, 0.0, 1.0))
    obs_rel = cov * np.clip(
        (0.35 + 0.35 * src_factor + 0.30 * q_mean) * age_factor * disag_penalty,
        0.05,
        1.0,
    )
    # Unobserved cells still get low spatial-context reliability bounded strictly below direct observations
    nbr_frac = df["nbr3_obs_frac"].to_numpy(dtype=np.float32)
    obs_rel = np.where(cov == 1, obs_rel, 0.12 * nbr_frac).astype(np.float32)
    uncertainty = np.clip(1.0 - obs_rel, 0.0, 1.0).astype(np.float32)

    df["thermal_reliability_fused"] = robust_fused
    df["observation_reliability"] = obs_rel
    df["observation_uncertainty"] = uncertainty
    return df
