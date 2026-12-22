"""Official Mission 01 / 12th-Hour Bonus Mission: THE BLACKOUT Pipeline.

Handles:
  1. Rigorous data cleaning & audit (terrain, weather_packets, thermal_packets, historical_transitions)
  2. Strict causal filtering (event_step <= cutoff_step AND available_step <= cutoff_step)
  3. Calibrated pairwise ignition transition model from historical_transitions.csv
  4. Empirical multi-source thermal sensor reliability calibration on CAL01
  5. Hybrid Physics-Ensemble + Bayesian Sensor Assimilation for hidden state reconstruction
     and 30-min (3-step) / 60-min (6-step) newly-affected probability forecasts
  6. Exact CAL01 validation metrics (Brier, LogLoss, ROC-AUC, Area MAE) comparing
     Naive Thermal Baseline vs Physics-Only vs Hybrid Assimilated
  7. Blind predictions export for BLIND01 and BLIND02 (40,960 rows)
  8. 6-Unit (U1..U6 from core_reference/resources.csv) containment benchmark under partial observability
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

BLACKOUT_DIR = config.BASE_DIR / "data" / "blackout"
BLACKOUT_PROCESSED_DIR = BLACKOUT_DIR / "processed"
BLACKOUT_PRED_PATH = BLACKOUT_DIR / "blackout_predictions_blind.csv"
BLACKOUT_CAL_PRED_PATH = BLACKOUT_DIR / "blackout_predictions_cal01.csv"
BLACKOUT_REPORT_PATH = BLACKOUT_DIR / "blackout_validation_report.json"
BLACKOUT_CONTAIN_PATH = BLACKOUT_DIR / "blackout_containment_plan.csv"
BLACKOUT_DASH_CACHE = BLACKOUT_DIR / "blackout_dashboard_data.json"

LAND_COVER_CODES = {"rock": 0, "grass": 1, "shrub": 2, "forest": 3}

NEIGHBORS = [
    (-1, 0, 100.0),
    (1, 0, 100.0),
    (0, -1, 100.0),
    (0, 1, 100.0),
    (-1, -1, 141.42),
    (-1, 1, 141.42),
    (1, -1, 141.42),
    (1, 1, 141.42),
]

N_ROWS = 64
N_COLS = 64
INIT_ROW, INIT_COL = 31, 31  # C2015 = 31*64 + 31 = 2015


def cell_id_to_rc(cell_id: str) -> tuple[int, int]:
    idx = int(str(cell_id)[1:])
    return idx // N_COLS, idx % N_COLS


def rc_to_cell_id(r: int, c: int) -> str:
    return f"C{r * N_COLS + c:04d}"


def load_and_clean_terrain(data_dir: Path = BLACKOUT_DIR) -> tuple[dict, dict]:
    raw = pd.read_csv(data_dir / "core_reference" / "terrain.csv")
    raw_rows = len(raw)

    # Convert elevation ft -> m BEFORE deduplication/averaging
    raw["elev_m"] = np.where(
        raw["elevation_unit"].astype(str).str.lower() == "ft",
        raw["elevation"] * 0.3048,
        raw["elevation"],
    )
    ft_converted = int((raw["elevation_unit"].astype(str).str.lower() == "ft").sum())

    # Replace sentinel values (-999) with NaN
    fuel_sentinel = int((raw["fuel_density"] < 0).sum())
    moist_sentinel = int((raw["fuel_moisture"] < 0).sum())
    raw.loc[(raw["fuel_density"] < 0) | (raw["fuel_density"] > 1.5), "fuel_density"] = np.nan
    raw.loc[(raw["fuel_moisture"] < 0) | (raw["fuel_moisture"] > 1.5), "fuel_moisture"] = np.nan

    # Deduplicate by cell_id using mean of valid numeric readings
    dups_removed = int(raw.duplicated("cell_id").sum())
    agg = (
        raw.groupby("cell_id", as_index=False)
        .agg({
            "x_m": "first",
            "y_m": "first",
            "elev_m": "mean",
            "fuel_density": "mean",
            "fuel_moisture": "mean",
            "land_cover": lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0],
        })
    )
    agg["idx"] = agg["cell_id"].str[1:].astype(int)
    agg = agg.sort_values("idx").reset_index(drop=True)

    fuel_na = int(agg["fuel_density"].isna().sum())
    moist_na = int(agg["fuel_moisture"].isna().sum())

    # Preserve missingness indicators BEFORE land-cover median imputation (Stage 2A rule: never replace with 0!)
    agg["fuel_missing_flag"] = agg["fuel_density"].isna().astype(np.int8)
    agg["moisture_missing_flag"] = agg["fuel_moisture"].isna().astype(np.int8)

    # Impute by land_cover median, then global median
    agg["fuel_density"] = agg.groupby("land_cover")["fuel_density"].transform(
        lambda s: s.fillna(s.median())
    ).fillna(agg["fuel_density"].median())
    agg["fuel_moisture"] = agg.groupby("land_cover")["fuel_moisture"].transform(
        lambda s: s.fillna(s.median())
    ).fillna(agg["fuel_moisture"].median())

    # Encode land-cover categories (ordinal code + 4 one-hot layers)
    agg["land_cover_code"] = agg["land_cover"].map(LAND_COVER_CODES).fillna(-1).astype(np.int8)

    elev = agg["elev_m"].values.astype(np.float32).reshape(N_ROWS, N_COLS)
    fuel = agg["fuel_density"].values.astype(np.float32).reshape(N_ROWS, N_COLS)
    moist = agg["fuel_moisture"].values.astype(np.float32).reshape(N_ROWS, N_COLS)
    land_cover = agg["land_cover"].to_numpy(dtype=str).reshape(N_ROWS, N_COLS)
    land_cover_code = agg["land_cover_code"].to_numpy(dtype=np.int8).reshape(N_ROWS, N_COLS)
    land_cover_onehot = {
        k: (land_cover == k).astype(np.float32) for k in ("rock", "grass", "shrub", "forest")
    }
    burnable = (land_cover != "rock").astype(bool)
    fuel_missing_mask = agg["fuel_missing_flag"].to_numpy(dtype=np.int8).reshape(N_ROWS, N_COLS)
    moisture_missing_mask = agg["moisture_missing_flag"].to_numpy(dtype=np.int8).reshape(N_ROWS, N_COLS)

    # Elevation gradients & derived terrain features (100 m grid spacing)
    dz_dr, dz_dc = np.gradient(elev, 100.0)
    slope_rad = np.arctan(np.sqrt(dz_dr ** 2 + dz_dc ** 2)).astype(np.float32)
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    aspect_rad = np.arctan2(-dz_dr, dz_dc).astype(np.float32)
    aspect_sin = np.sin(aspect_rad).astype(np.float32)
    aspect_cos = np.cos(aspect_rad).astype(np.float32)
    fuel_dryness = (fuel * (1.0 - moist)).astype(np.float32)

    audit = {
        "raw_rows": raw_rows,
        "clean_cells": len(agg),
        "duplicates_removed": dups_removed,
        "elevation_ft_converted": ft_converted,
        "fuel_sentinels_cleaned": fuel_sentinel,
        "moisture_sentinels_cleaned": moist_sentinel,
        "fuel_nans_imputed": fuel_na,
        "moisture_nans_imputed": moist_na,
        "burnable_cells": int(burnable.sum()),
        "non_burnable_rock_cells": int((~burnable).sum()),
    }
    terrain = {
        "elev": elev,
        "fuel": fuel,
        "moist": moist,
        "dz_dr": dz_dr.astype(np.float32),
        "dz_dc": dz_dc.astype(np.float32),
        "slope_rad": slope_rad,
        "slope_deg": slope_deg,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
        "fuel_dryness": fuel_dryness,
        "land_cover": land_cover,
        "land_cover_code": land_cover_code,
        "land_cover_onehot": land_cover_onehot,
        "burnable": burnable,
        "fuel_missing_mask": fuel_missing_mask,
        "moisture_missing_mask": moisture_missing_mask,
        "df": agg,
    }
    return terrain, audit


def clean_core_weather(data_dir: Path = BLACKOUT_DIR) -> tuple[pd.DataFrame, dict]:
    """Stage 2B: Preprocesses core_reference/weather.csv (dedup, km/h->m/s, validation, indicators)."""
    cw = pd.read_csv(data_dir / "core_reference" / "weather.csv")
    raw_rows = len(cw)
    dups = int(cw.duplicated(["station_id", "hour"]).sum())
    cw = cw.drop_duplicates(["station_id", "hour"]).copy()

    kmh_mask = cw["speed_unit"].astype(str).str.lower() == "km/h"
    cw["speed_ms"] = np.where(kmh_mask, cw["wind_speed"] / 3.6, cw["wind_speed"])

    raw_na_spd = int(cw["speed_ms"].isna().sum())
    bad_spd = cw["speed_ms"].isna() | (cw["speed_ms"] < 0.0) | (cw["speed_ms"] > 35.0)
    bad_dir = cw["wind_from_deg"].isna() | (cw["wind_from_deg"] < 0.0) | (cw["wind_from_deg"] > 360.0)
    bad_temp = cw["temp_c"].isna() | (cw["temp_c"] < -10.0) | (cw["temp_c"] > 60.0)
    bad_hum = cw["humidity_pct"].isna() | (cw["humidity_pct"] < 0.0) | (cw["humidity_pct"] > 100.0)

    cw["speed_missing"] = bad_spd.astype(np.int8)
    cw["dir_missing"] = bad_dir.astype(np.int8)
    cw["temp_missing"] = bad_temp.astype(np.int8)
    cw["hum_missing"] = bad_hum.astype(np.int8)
    cw["station_row"] = (cw["y_m"].astype(float) / 100.0).round(1)
    cw["station_col"] = (cw["x_m"].astype(float) / 100.0).round(1)

    cw.loc[bad_spd, "speed_ms"] = np.nan
    cw.loc[bad_dir, "wind_from_deg"] = np.nan
    cw.loc[bad_temp, "temp_c"] = np.nan
    cw.loc[bad_hum, "humidity_pct"] = np.nan

    audit = {
        "raw_rows": raw_rows,
        "duplicates_removed": dups,
        "unique_rows": len(cw),
        "kmh_converted_to_ms": int(kmh_mask.sum()),
        "missing_speed_rows": raw_na_spd,
        "invalid_speed_rejected": int((bad_spd & cw["wind_speed"].notna()).sum()),
        "invalid_dir_rejected": int(bad_dir.sum()),
        "invalid_temp_rejected": int(bad_temp.sum()),
        "invalid_hum_rejected": int(bad_hum.sum()),
        "valid_rows": int((~(bad_spd | bad_dir | bad_temp | bad_hum)).sum()),
    }
    return cw, audit


def clean_historical_transitions(data_dir: Path = BLACKOUT_DIR) -> tuple[pd.DataFrame, dict]:
    """Stage 2: Deduplicates historical_transitions.csv and imputes missing moisture with flag."""
    ht_raw = pd.read_csv(data_dir / "core_reference" / "historical_transitions.csv")
    raw_rows = len(ht_raw)
    dup_rows = int(ht_raw.duplicated().sum())
    ht = ht_raw.drop_duplicates().reset_index(drop=True)
    na_moist = int(ht["moisture"].isna().sum())
    ht["moisture_missing"] = ht["moisture"].isna().astype(np.int8)
    ht["moisture"] = ht["moisture"].fillna(ht["moisture"].median())
    audit = {
        "raw_rows": raw_rows,
        "duplicates_removed": dup_rows,
        "unique_rows": len(ht),
        "moisture_nans_imputed": na_moist,
        "valid_rows": len(ht),
    }
    return ht, audit


def train_transition_model(data_dir: Path = BLACKOUT_DIR) -> tuple[LogisticRegression, dict]:
    """Trains calibrated pairwise ignition model using GroupKFold(scenario_id) CV.

    Compares raw (12,120) vs deduplicated (12,000) sets transparently and uses the
    deduplicated set so duplicate rows cannot overweight transition probabilities.
    """
    ht_raw = pd.read_csv(data_dir / "core_reference" / "historical_transitions.csv")
    raw_rows = len(ht_raw)
    dup_rows = int(ht_raw.duplicated().sum())
    ht = ht_raw.drop_duplicates().reset_index(drop=True)
    na_moist = int(ht["moisture"].isna().sum())
    ht["moisture"] = ht["moisture"].fillna(ht["moisture"].median())

    ht_raw_clean = ht_raw.copy()
    ht_raw_clean["moisture"] = ht_raw_clean["moisture"].fillna(ht_raw_clean["moisture"].median())

    feats = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]

    def _eval_group_cv(df_in: pd.DataFrame) -> tuple[LogisticRegression, dict]:
        X_in = df_in[feats].values
        y_in = df_in["ignited_next_step"].values
        g_in = df_in["scenario_id"].values
        gkf = GroupKFold(n_splits=5)
        aucs, briers, lls = [], [], []
        for tr, va in gkf.split(X_in, y_in, groups=g_in):
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(X_in[tr], y_in[tr])
            p = clf.predict_proba(X_in[va])[:, 1]
            aucs.append(roc_auc_score(y_in[va], p))
            briers.append(brier_score_loss(y_in[va], p))
            lls.append(log_loss(y_in[va], p))
        fitted = LogisticRegression(C=1.0, max_iter=500).fit(X_in, y_in)
        return fitted, {
            "rows": len(df_in),
            "positive_rate": round(float(y_in.mean()), 5),
            "cv_method": "GroupKFold(n_splits=5, group=scenario_id)",
            "cv_roc_auc": round(float(np.mean(aucs)), 4),
            "cv_brier": round(float(np.mean(briers)), 4),
            "cv_log_loss": round(float(np.mean(lls)), 4),
        }

    _, raw_cv = _eval_group_cv(ht_raw_clean)
    model, dedup_cv = _eval_group_cv(ht)

    report = {
        "raw_rows": raw_rows,
        "duplicates_removed": dup_rows,
        "dedup_rows": len(ht),
        "moisture_nans_imputed": na_moist,
        "raw_group_cv": raw_cv,
        "dedup_group_cv": dedup_cv,
        "cv_roc_auc": dedup_cv["cv_roc_auc"],
        "cv_brier": dedup_cv["cv_brier"],
        "cv_log_loss": dedup_cv["cv_log_loss"],
        "intercept": round(float(model.intercept_[0]), 4),
        "coefficients": {k: round(float(v), 4) for k, v in zip(feats, model.coef_[0])},
    }
    return model, report


def clean_weather_packets(data_dir: Path = BLACKOUT_DIR) -> tuple[pd.DataFrame, dict]:
    wp = pd.read_csv(data_dir / "weather_packets.csv")
    raw_rows = len(wp)
    dups = int(wp.duplicated("packet_id").sum())
    wp = wp.drop_duplicates("packet_id").copy()

    kmh_count = int((wp["speed_unit"].astype(str).str.lower() == "km/h").sum())
    wp["speed_ms"] = np.where(
        wp["speed_unit"].astype(str).str.lower() == "km/h",
        wp["wind_speed"] / 3.6,
        wp["wind_speed"],
    )

    bad_spd = (wp["speed_ms"] < 0) | (wp["speed_ms"] > 35) | wp["speed_ms"].isna()
    bad_dir = (wp["wind_from_deg"] < 0) | (wp["wind_from_deg"] > 360) | wp["wind_from_deg"].isna()
    bad_temp = (wp["temp_c"] < -10) | (wp["temp_c"] > 60) | wp["temp_c"].isna()
    bad_hum = (wp["humidity_pct"] < 0) | (wp["humidity_pct"] > 100) | wp["humidity_pct"].isna()

    wp["speed_missing"] = bad_spd.astype(np.int8)
    wp["dir_missing"] = bad_dir.astype(np.int8)
    wp["temp_missing"] = bad_temp.astype(np.int8)
    wp["hum_missing"] = bad_hum.astype(np.int8)
    wp["is_valid_wind_vector"] = (~(bad_spd | bad_dir)).astype(np.int8)
    wp["station_row"] = (wp["y_m"].astype(float) / 100.0).round(1)
    wp["station_col"] = (wp["x_m"].astype(float) / 100.0).round(1)

    wp.loc[bad_spd, "speed_ms"] = np.nan
    wp.loc[bad_dir, "wind_from_deg"] = np.nan
    wp.loc[bad_temp, "temp_c"] = np.nan
    wp.loc[bad_hum, "humidity_pct"] = np.nan

    audit = {
        "raw_rows": raw_rows,
        "duplicates_removed": dups,
        "kmh_converted_to_ms": kmh_count,
        "invalid_wind_speed_rejected": int(bad_spd.sum()),
        "invalid_wind_dir_rejected": int(bad_dir.sum()),
        "invalid_temp_rejected": int(bad_temp.sum()),
        "invalid_humidity_rejected": int(bad_hum.sum()),
        "valid_wind_vector_rows": int(wp["is_valid_wind_vector"].sum()),
    }
    return wp, audit


def clean_thermal_packets(data_dir: Path = BLACKOUT_DIR) -> tuple[pd.DataFrame, dict]:
    tp = pd.read_csv(data_dir / "thermal_packets.csv")
    raw_rows = len(tp)
    dups = int(tp.duplicated("packet_id").sum())
    tp = tp.drop_duplicates("packet_id").copy()

    pct_count = int((tp["thermal_unit"].astype(str).str.lower() == "pct").sum())
    tp["val"] = np.where(
        tp["thermal_unit"].astype(str).str.lower() == "pct",
        tp["thermal_value"] / 100.0,
        tp["thermal_value"],
    )
    bad_val = tp["val"].isna() | (tp["val"] < 0.0) | (tp["val"] > 1.0)
    tp["thermal_invalid_or_missing"] = bad_val.astype(np.int8)
    tp["is_valid"] = (~bad_val).astype(np.int8)
    tp.loc[bad_val, "val"] = np.nan

    tp["row"] = tp["cell_id"].str[1:].astype(int) // N_COLS
    tp["col"] = tp["cell_id"].str[1:].astype(int) % N_COLS

    audit = {
        "raw_rows": raw_rows,
        "duplicates_removed": dups,
        "pct_converted_to_fraction": pct_count,
        "invalid_or_missing_values_rejected": int(bad_val.sum()),
        "valid_packets": int(tp["is_valid"].sum()),
        "mean_latency_steps": round(float((tp["available_step"] - tp["event_step"]).mean()), 2),
        "max_latency_steps": int((tp["available_step"] - tp["event_step"]).max()),
    }
    return tp, audit


def calibrate_sensor_likelihood(
    tp: pd.DataFrame,
    cal_truth: pd.DataFrame,
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
) -> dict:
    """Empirically fits per-source thermal mean/std conditioned on true state using ONLY fit_cutoffs.

    Strictly separates fit checkpoints (default [18, 30, 42]) from holdout checkpoints ([54, 66])
    to prevent intra-CAL01 calibration leakage.
    """
    cal = tp[(tp["scenario_id"] == "CAL01") & tp["val"].notna()].copy()
    truth_fit = cal_truth[cal_truth["cutoff_step"].isin(fit_cutoffs)]
    m = cal.merge(
        truth_fit,
        left_on=["scenario_id", "event_step", "cell_id"],
        right_on=["scenario_id", "cutoff_step", "cell_id"],
        how="inner",
    )
    stats = {}
    for src, g in m.groupby("source_id"):
        g_burn = g[g["burning_now"] == 1]["val"].clip(0, 1)
        g_out = g[(g["affected_now"] == 1) & (g["burning_now"] == 0)]["val"].clip(0, 1)
        g_unb = g[g["affected_now"] == 0]["val"].clip(0, 1)
        stats[src] = {
            "n_matched": int(len(g)),
            "burn_mean": round(float(g_burn.mean()), 4),
            "burn_std": round(float(max(g_burn.std(), 0.14)), 4),
            "out_mean": round(float(g_out.mean()), 4),
            "out_std": round(float(max(g_out.std(), 0.16)), 4),
            "unb_mean": round(float(g_unb.mean()), 4),
            "unb_std": round(float(max(g_unb.std(), 0.16)), 4),
            "mean_quality_hint": round(float(g["quality_hint"].mean()), 3),
            "snr": round(float((g_burn.mean() - g_unb.mean()) / max(g_unb.std(), 0.05)), 3),
        }
    return stats


def reconstruct_causal_wind(
    wp_scen: pd.DataFrame,
    cutoff_step: int,
    max_step: int,
) -> list[dict]:
    """Strictly causal wind trajectory using ONLY packets with available_step <= cutoff_step
    and event_step <= cutoff_step. Projects the most recent reliable wind forward for forecast steps.
    """
    avail = wp_scen[
        (wp_scen["available_step"] <= cutoff_step)
        & (wp_scen["event_step"] <= cutoff_step)
        & wp_scen["speed_ms"].notna()
        & wp_scen["wind_from_deg"].notna()
    ].copy()

    # Fallback default if no packets exist yet
    if len(avail) == 0:
        return [{"step": s, "speed_ms": 7.5, "wind_from_deg": 75.0, "temp_c": 24.0, "humidity_pct": 40.0, "n_packets": 0}
                for s in range(max_step + 1)]

    # Vectorized circular components
    rad = np.radians(avail["wind_from_deg"].values)
    avail["sin_f"] = np.sin(rad)
    avail["cos_f"] = np.cos(rad)

    traj = []
    last_good = None
    for s in range(max_step + 1):
        if s <= cutoff_step:
            # Kernel-weighted window around step s (gives smooth wind shifts without outlier spikes)
            dt = np.abs(avail["event_step"].values - s)
            w_mask = dt <= 4
            if not np.any(w_mask):
                w_mask = dt <= 10
            if np.any(w_mask):
                sub = avail.loc[w_mask]
                wt = np.exp(-0.5 * (dt[w_mask] / 2.2) ** 2)
                spd = float(np.average(sub["speed_ms"].values, weights=wt))
                sf = float(np.average(sub["sin_f"].values, weights=wt))
                cf = float(np.average(sub["cos_f"].values, weights=wt))
                fd = float((np.degrees(np.arctan2(sf, cf)) + 360.0) % 360.0)
                t_sub = sub["temp_c"].dropna()
                h_sub = sub["humidity_pct"].dropna()
                rec = {
                    "step": s,
                    "speed_ms": round(spd, 2),
                    "wind_from_deg": round(fd, 1),
                    "temp_c": round(float(t_sub.median()), 1) if len(t_sub) else (last_good["temp_c"] if last_good else 25.0),
                    "humidity_pct": round(float(h_sub.median()), 1) if len(h_sub) else (last_good["humidity_pct"] if last_good else 40.0),
                    "n_packets": int(np.sum(dt <= 1)),
                }
                last_good = rec
            else:
                rec = dict(last_good) if last_good else {"speed_ms": 7.5, "wind_from_deg": 75.0, "temp_c": 24.0, "humidity_pct": 40.0, "n_packets": 0}
                rec["step"] = s
                rec["n_packets"] = 0
            traj.append(rec)
        else:
            # Causal forecast persistence beyond cutoff_step (no future leakage!)
            rec = dict(last_good)
            rec["step"] = s
            rec["n_packets"] = 0
            traj.append(rec)
    return traj


def _precompute_neighbor_probs(
    terrain: dict,
    model: LogisticRegression,
    wind_step: dict,
    prob_scale: float = 1.0,
) -> list[np.ndarray]:
    """Computes pairwise ignition probabilities for all 8 neighbor offsets at a given wind step."""
    elev = terrain["elev"]
    fuel = terrain["fuel"]
    moist = terrain["moist"]
    b0 = float(model.intercept_[0])
    c_fuel, c_moist, c_slp, c_wind, c_dist = [float(x) for x in model.coef_[0]]

    # Empirically verified dataset coordinate convention (0.9594 AUC vs 0.9197/0.8602):
    # w_dc = -sin(wind_from_deg), w_dr = -cos(wind_from_deg)
    rad = np.radians(wind_step["wind_from_deg"])
    w_dc = -np.sin(rad)
    w_dr = -np.cos(rad)
    spd = float(wind_step["speed_ms"])

    probs = []
    for dr, dc, dist in NEIGHBORS:
        sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
        sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
        dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
        dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)

        d_elev = elev[dr0:dr1, dc0:dc1] - elev[sr0:sr1, sc0:sc1]
        slp = np.degrees(np.arctan(d_elev / dist))
        w_proj = spd * ((dr * w_dr + dc * w_dc) / (dist / 100.0))
        logit = (
            b0
            + c_fuel * fuel[dr0:dr1, dc0:dc1]
            + c_moist * moist[dr0:dr1, dc0:dc1]
            + c_slp * slp
            + c_wind * w_proj
            + c_dist * dist
        )
        p = (1.0 / (1.0 + np.exp(-np.clip(logit, -20, 20)))) * prob_scale
        probs.append(np.clip(p, 0.0, 0.995).astype(np.float32))
    return probs


def _build_obs_log_likelihood_by_step(
    tp_scen: pd.DataFrame,
    cutoff_step: int,
    sensor_stats: dict,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For each event_step <= cutoff_step, accumulates causal sensor log-likelihood adjustments
    for P(burning | obs) vs P(burned_out | obs) vs P(unburned | obs).
    """
    avail = tp_scen[
        (tp_scen["available_step"] <= cutoff_step)
        & (tp_scen["event_step"] <= cutoff_step)
        & tp_scen["val"].notna()
    ]
    by_step: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if len(avail) == 0:
        return by_step

    vals = np.clip(avail["val"].values, 0.0, 1.0)
    srcs = avail["source_id"].values
    qs = np.clip(avail["quality_hint"].values, 0.15, 1.0)
    steps = avail["event_step"].values
    rows = avail["row"].values
    cols = avail["col"].values

    for i in range(len(avail)):
        st = int(steps[i])
        if st not in by_step:
            by_step[st] = (
                np.zeros((N_ROWS, N_COLS), dtype=np.float32),
                np.zeros((N_ROWS, N_COLS), dtype=np.float32),
                np.zeros((N_ROWS, N_COLS), dtype=np.float32),
            )
        spec = sensor_stats.get(srcs[i])
        if not spec:
            continue
        v = float(vals[i])
        q = float(qs[i])
        # Gaussian log-likelihood (tempered by quality hint & source weight to avoid overconfidence)
        ll_b = -0.5 * ((v - spec["burn_mean"]) / spec["burn_std"]) ** 2 - np.log(spec["burn_std"])
        ll_o = -0.5 * ((v - spec["out_mean"]) / spec["out_std"]) ** 2 - np.log(spec["out_std"])
        ll_u = -0.5 * ((v - spec["unb_mean"]) / spec["unb_std"]) ** 2 - np.log(spec["unb_std"])
        # Tempered Bayes weight
        w = 0.55 * q
        r, c = int(rows[i]), int(cols[i])
        by_step[st][0][r, c] += w * ll_b
        by_step[st][1][r, c] += w * ll_o
        by_step[st][2][r, c] += w * ll_u
    return by_step


def _logsumexp_probs(lb: np.ndarray, lo: np.ndarray, lu: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.maximum(np.maximum(lb, lo), lu)
    eb = np.exp(lb - m)
    eo = np.exp(lo - m)
    eu = np.exp(lu - m)
    s = eb + eo + eu + 1e-12
    return eb / s, eo / s, eu / s


def run_scenario_checkpoint(
    terrain: dict,
    model: LogisticRegression,
    wind_traj: list[dict],
    tp_scen: pd.DataFrame,
    sensor_stats: dict,
    cutoff_step: int,
    burn_life: int = 8,
    n_ensemble: int = 36,
    assimilate: bool = True,
    seed: int = 42,
    prob_scale: float = 1.0,
) -> dict:
    """Runs causal forward ensemble physics + Bayesian sensor likelihood assimilation.

    Returns exact cell-level probabilities for:
      - p_burning_now
      - p_affected_now
      - p_new_affected_3 (30 min, conditioned on unaffected at cutoff_step)
      - p_new_affected_6 (60 min, conditioned on unaffected at cutoff_step)
      - uncertainty (Bernoulli entropy proxy for UI & active drone dispatch)
      - physics_only_affected / raw_obs_grid (for comparison)
    """
    burnable = terrain["burnable"]
    rng = np.random.default_rng(seed + cutoff_step * 17)
    ll_by_step = _build_obs_log_likelihood_by_step(tp_scen, cutoff_step, sensor_stats) if assimilate else {}

    # Precompute neighbor ignition probabilities per step (with slight wind jitter applied per particle)
    base_probs_by_step = [
        _precompute_neighbor_probs(terrain, model, wind_traj[s], prob_scale=prob_scale)
        for s in range(cutoff_step + 7)
    ]

    # Track soft sensor-evidence map, coverage & multi-sensor disagreement near cutoff
    obs_count = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_sum = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_sum_sq = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_burn_ll = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_out_ll = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_unb_ll = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    obs_latest_val = np.full((N_ROWS, N_COLS), np.nan, dtype=np.float32)

    avail_tp = tp_scen[
        (tp_scen["available_step"] <= cutoff_step)
        & (tp_scen["event_step"] <= cutoff_step)
        & tp_scen["val"].notna()
    ]
    if len(avail_tp) > 0:
        recent = avail_tp[avail_tp["event_step"] >= max(0, cutoff_step - 3)]
        if len(recent) > 0:
            rr = recent["row"].to_numpy(dtype=np.int32)
            cc = recent["col"].to_numpy(dtype=np.int32)
            vv = np.clip(recent["val"].to_numpy(dtype=np.float32), 0.0, 1.0)
            np.add.at(obs_count, (rr, cc), 1.0)
            np.add.at(obs_sum, (rr, cc), vv)
            np.add.at(obs_sum_sq, (rr, cc), vv * vv)
            obs_latest_val[rr, cc] = vv
        # Decay-weighted LLR near cutoff (sharpest evidence for current state)
        for st, (lb, lo, lu) in ll_by_step.items():
            age = cutoff_step - st
            if age <= 3:
                decay = np.exp(-0.55 * age)
                obs_burn_ll += decay * lb
                obs_out_ll += decay * lo
                obs_unb_ll += decay * lu

    obs_mean = obs_sum / np.maximum(obs_count, 1.0)
    obs_var = np.maximum(0.0, (obs_sum_sq / np.maximum(obs_count, 1.0)) - obs_mean ** 2)
    sensor_disagreement = np.where(obs_count >= 2.0, np.sqrt(obs_var), 0.0).astype(np.float32)
    obs_coverage = np.clip(obs_count / 3.0, 0.0, 1.0).astype(np.float32)

    # Run ensemble of stochastic simulations t=0 -> cutoff_step
    sum_burn = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    sum_aff = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    sum_new3 = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    sum_new6 = np.zeros((N_ROWS, N_COLS), dtype=np.float32)

    # Mild online Bayesian assimilation happens cleanly at the posterior step below
    # (NO spontaneous hard-ignition of isolated false-positive thermal spikes!)
    for p_idx in range(n_ensemble):
        st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)  # 0=unburned, 1=burning, 2=burned_out
        life = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
        st[INIT_ROW, INIT_COL] = 1
        life[INIT_ROW, INIT_COL] = burn_life

        # Small particle jitter in burn duration captures stochastic heterogeneity
        p_burn_life = max(3, burn_life + int(rng.choice([-1, 0, 0, 1])))
        # Mild particle factor on spread rate to capture model uncertainty
        spread_jit = float(np.clip(rng.normal(1.0, 0.08), 0.80, 1.22))

        for s in range(1, cutoff_step + 1):
            burn = (st == 1)
            stay = np.ones((N_ROWS, N_COLS), dtype=np.float32)
            probs = base_probs_by_step[s]
            for ni, (dr, dc, _) in enumerate(NEIGHBORS):
                sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
                sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
                dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
                dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)
                sb = burn[sr0:sr1, sc0:sc1]
                if not np.any(sb):
                    continue
                p_mat = np.clip(probs[ni] * spread_jit, 0.0, 0.995)
                stay[dr0:dr1, dc0:dc1] *= np.where(sb, 1.0 - p_mat, 1.0)

            p_ign = (1.0 - stay) * (st == 0) * burnable
            ign = rng.random((N_ROWS, N_COLS)) < p_ign

            life[burn] -= 1
            st[burn & (life <= 0)] = 2
            st[ign] = 1
            life[ign] = p_burn_life

        aff_now = (st > 0)
        burn_now = (st == 1)
        sum_burn += burn_now.astype(np.float32)
        sum_aff += aff_now.astype(np.float32)

        # Roll forward 6 steps from exact particle state for 30m / 60m newly affected forecast
        st_f = st.copy()
        life_f = life.copy()
        for f_step in range(1, 7):
            burn_f = (st_f == 1)
            stay_f = np.ones((N_ROWS, N_COLS), dtype=np.float32)
            probs_f = base_probs_by_step[cutoff_step + f_step]
            for ni, (dr, dc, _) in enumerate(NEIGHBORS):
                sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
                sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
                dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
                dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)
                sb = burn_f[sr0:sr1, sc0:sc1]
                if not np.any(sb):
                    continue
                p_mat = np.clip(probs_f[ni] * spread_jit, 0.0, 0.995)
                stay_f[dr0:dr1, dc0:dc1] *= np.where(sb, 1.0 - p_mat, 1.0)
            p_ign_f = (1.0 - stay_f) * (st_f == 0) * burnable
            ign_f = rng.random((N_ROWS, N_COLS)) < p_ign_f
            life_f[burn_f] -= 1
            st_f[burn_f & (life_f <= 0)] = 2
            st_f[ign_f] = 1
            life_f[ign_f] = p_burn_life
            if f_step == 3:
                sum_new3 += ((~aff_now) & (st_f > 0)).astype(np.float32)
            if f_step == 6:
                sum_new6 += ((~aff_now) & (st_f > 0)).astype(np.float32)

    prior_burn = np.clip(sum_burn / n_ensemble, 1e-4, 1 - 1e-4)
    prior_aff = np.clip(sum_aff / n_ensemble, 1e-4, 1 - 1e-4)
    prior_out = np.clip(prior_aff - prior_burn, 1e-4, 1 - 1e-4)
    prior_unb = np.clip(1.0 - prior_aff, 1e-4, 1 - 1e-4)

    if assimilate:
        # Tempered & clipped Bayesian update: prevents heavy-tailed sensor false alarms
        # from dominating the calibrated physics prior while sharply separating true front cells!
        w_lik = np.where(prior_aff > 0.01, 0.34, 0.14).astype(np.float32)
        dlb = np.clip(obs_burn_ll - obs_unb_ll, -5.0, 5.0)
        dlo = np.clip(obs_out_ll - obs_unb_ll, -4.0, 4.0)
        lb = np.log(prior_burn) + w_lik * dlb
        lo = np.log(prior_out) + 0.25 * w_lik * dlo
        lu = np.log(prior_unb)
        post_burn, post_out, post_unb = _logsumexp_probs(lb, lo, lu)
        post_aff = np.clip(post_burn + post_out, 0.0, 1.0)
    else:
        post_burn, post_aff = prior_burn, prior_aff

    # Enforce burnable mask strictly
    post_burn = np.where(burnable, post_burn, 0.0)
    post_aff = np.where(burnable, post_aff, 0.0)

    # Condition newly-affected forecasts cleanly on being unaffected at cutoff
    p_unaff_prior = np.clip(1.0 - prior_aff, 0.02, 1.0)
    cond3 = np.clip((sum_new3 / n_ensemble) / p_unaff_prior, 0.0, 1.0)
    cond6 = np.clip((sum_new6 / n_ensemble) / p_unaff_prior, 0.0, 1.0)
    post_new3 = np.where(burnable, np.clip((1.0 - post_aff) * cond3, 0.0, 1.0), 0.0)
    post_new6 = np.where(burnable, np.clip((1.0 - post_aff) * cond6, 0.0, 1.0), 0.0)
    # Monotonicity guarantee: 60-min horizon >= 30-min horizon
    post_new6 = np.maximum(post_new6, post_new3)

    # Mild spatial coherence smoothing preserves crisp boundaries while eliminating MC speckle
    post_burn = np.clip(np.where(burnable, 0.86 * post_burn + 0.14 * gaussian_filter(post_burn, 0.65), 0.0), 1e-5, 1 - 1e-5)
    post_aff = np.clip(np.where(burnable, 0.90 * post_aff + 0.10 * gaussian_filter(post_aff, 0.6), 0.0), 1e-5, 1 - 1e-5)
    post_new3 = np.clip(np.where(burnable, 0.85 * post_new3 + 0.15 * gaussian_filter(post_new3, 0.65), 0.0), 1e-5, 1 - 1e-5)
    post_new6 = np.clip(np.where(burnable, 0.85 * post_new6 + 0.15 * gaussian_filter(post_new6, 0.65), 0.0), 1e-5, 1 - 1e-5)
    post_new6 = np.maximum(post_new6, post_new3)
    post_aff = np.maximum(post_aff, post_burn)

    # Zero non-burnable rock exactly
    post_burn[~burnable] = 0.0
    post_aff[~burnable] = 0.0
    post_new3[~burnable] = 0.0
    post_new6[~burnable] = 0.0

    # Uncertainty map = Bernoulli variance of burning/affected + blackout gap penalty
    obs_gap = np.clip(1.0 - obs_count / 2.0, 0.0, 1.0)
    uncertainty = np.clip(4.0 * post_burn * (1.0 - post_burn) * (0.45 + 0.55 * obs_gap), 0.0, 1.0)

    return {
        "p_burning_now": post_burn.astype(np.float32),
        "p_affected_now": post_aff.astype(np.float32),
        "p_new_affected_3": post_new3.astype(np.float32),
        "p_new_affected_6": post_new6.astype(np.float32),
        "uncertainty": uncertainty.astype(np.float32),
        "sensor_disagreement": sensor_disagreement,
        "obs_coverage": obs_coverage,
        "obs_count": obs_count,
        "wind_at_cutoff": wind_traj[cutoff_step],
    }


def _score_predictions(y_true: np.ndarray, p_pred: np.ndarray) -> dict:
    p_clip = np.clip(p_pred, 1e-5, 1 - 1e-5)
    return {
        "brier": round(float(brier_score_loss(y_true, p_clip)), 5),
        "log_loss": round(float(log_loss(y_true, p_clip, labels=[0, 1])), 5),
        "roc_auc": round(float(roc_auc_score(y_true, p_clip)), 4) if len(np.unique(y_true)) > 1 else 1.0,
        "area_mae_cells": round(float(abs(p_pred.sum() - y_true.sum())), 1),
    }


def _tune_burn_life_and_scale(
    terrain: dict,
    model: LogisticRegression,
    wp_cal: pd.DataFrame,
    tp_cal: pd.DataFrame,
    cal_truth: pd.DataFrame,
    sensor_stats: dict,
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
) -> tuple[int, float]:
    """Grid search strictly on CAL01 fit_cutoffs ([18, 30, 42]), holding out [54, 66] completely."""
    best = (8, 1.0)
    best_score = 999.0
    wind_cache = {cs: reconstruct_causal_wind(wp_cal, cs, cs + 7) for cs in fit_cutoffs}
    for bl in (4, 5, 6, 7):
        for sc in (0.78, 0.88, 0.96, 1.05):
            errs = []
            for cs in fit_cutoffs:
                res = run_scenario_checkpoint(
                    terrain, model, wind_cache[cs], tp_cal, sensor_stats,
                    cutoff_step=cs, burn_life=bl, n_ensemble=14, assimilate=False, seed=42, prob_scale=sc,
                )
                g = cal_truth[cal_truth["cutoff_step"] == cs]
                errs.append(brier_score_loss(g["burning_now"].values, res["p_burning_now"].ravel()))
                errs.append(brier_score_loss(g["affected_now"].values, res["p_affected_now"].ravel()))
            m_err = float(np.mean(errs))
            if m_err < best_score:
                best_score = m_err
                best = (bl, sc)
    return best


def run_six_unit_containment_benchmark(
    terrain: dict,
    model: LogisticRegression,
    wind_traj: list[dict],
    resources_df: pd.DataFrame,
    scenario_id: str = "BLIND01",
    burn_life: int = 8,
    prob_scale: float = 1.0,
    max_ticks: int = 72,
    seed: int = 42,
    start_intervention_step: int = 0,
    causal_wind_by_step: list[dict] | None = None,
) -> dict:
    """Evaluates the 6 official units (U1..U6) from core_reference/resources.csv
    under exact speeds, capacities, and cooldowns.

    When start_intervention_step > 0 (e.g. t=18 mid-fire blackout!), fire spreads uncontested
    until that step and then U1..U6 deploy using ONLY causal reconstructed wind at each tick
    (causal_wind_by_step[step]) — genuinely stress-testing capacity, cooldown, and wind shifts!
    """
    burnable = terrain["burnable"]
    results = {}
    action_log = []

    for strategy in ("none", "greedy", "optimised_mas"):
        rng = np.random.default_rng(seed)
        st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
        life = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
        st[INIT_ROW, INIT_COL] = 1
        life[INIT_ROW, INIT_COL] = burn_life

        units = []
        for _, u in resources_df.iterrows():
            ur, uc = cell_id_to_rc(u["start_cell"])
            units.append({
                "id": u["unit_id"],
                "r": float(ur),
                "c": float(uc),
                "speed_cells_per_tick": float(u["speed_m_per_min"]) * 10.0 / 100.0,
                "capacity": int(u["capacity_cells"]),
                "remaining": int(u["capacity_cells"]),
                "cooldown_ticks": max(1, int(round(float(u["cooldown_min"]) / 10.0))),
                "cooldown": 0,
                "target": None,
                "dist_km": 0.0,
                "extinguished": 0,
            })

        containment_tick = None
        for step in range(1, max_ticks + 1):
            ws = wind_traj[min(step, len(wind_traj) - 1)]
            # Dispatch uses strictly causal wind estimate when provided (zero future leakage)
            ws_plan = causal_wind_by_step[min(step, len(causal_wind_by_step) - 1)] if causal_wind_by_step else ws
            rad = np.radians(ws_plan["wind_from_deg"])
            w_dc, w_dr = -np.sin(rad), -np.cos(rad)

            if strategy != "none" and step >= start_intervention_step:
                burning_rc = np.argwhere(st == 1)
                if len(burning_rc) > 0:
                    ready_units = []
                    for u in units:
                        if u["cooldown"] > 0:
                            u["cooldown"] -= 1
                            if u["cooldown"] == 0:
                                u["remaining"] = u["capacity"]
                            continue
                        if u["remaining"] <= 0:
                            u["cooldown"] = u["cooldown_ticks"]
                            u["target"] = None
                            continue
                        ready_units.append(u)

                    assigned_targets: dict[str, tuple[int, int]] = {}
                    if ready_units and strategy == "optimised_mas":
                        burn_f = (st == 1).astype(np.float32)
                        unb_f = ((st == 0) & burnable).astype(np.float32)
                        local_burn = uniform_filter(burn_f, size=3, mode="constant") * 9.0
                        local_unb = uniform_filter(unb_f, size=3, mode="constant") * 9.0

                        br_r = burning_rc[:, 0]
                        br_c = burning_rc[:, 1]
                        dr_v = br_r - INIT_ROW
                        dc_v = br_c - INIT_COL
                        downwind = np.maximum(0.0, (dr_v * w_dr + dc_v * w_dc) / (np.hypot(dr_v, dc_v) + 1.0))
                        # Spread-stopping leverage: high local flame density + unburned downwind frontier
                        leverage = (
                            local_burn[br_r, br_c] * (0.40 + 0.16 * local_unb[br_r, br_c])
                            * (1.0 + 0.65 * downwind + 0.45 * terrain["fuel"][br_r, br_c])
                        )

                        # Candidate pool: union of top global spread frontiers AND each unit's top local high-value targets
                        cand_map: dict[tuple[int, int], float] = {}
                        g_order = np.argsort(-leverage)
                        for idx in g_order:
                            rr, cc = int(br_r[idx]), int(br_c[idx])
                            if len(burning_rc) > 12 and any(max(abs(rr - pr), abs(cc - pc)) <= 2 for pr, pc in cand_map):
                                continue
                            cand_map[(rr, cc)] = float(leverage[idx])
                            if len(cand_map) >= 12:
                                break

                        for u in ready_units:
                            # Retain valid active target to prevent zig-zagging
                            if u["target"] is not None:
                                tr0, tc0 = u["target"]
                                if st[tr0, tc0] == 1:
                                    cand_map[(tr0, tc0)] = max(
                                        cand_map.get((tr0, tc0), 0.0),
                                        float(local_burn[tr0, tc0] * (0.5 + 0.15 * local_unb[tr0, tc0])),
                                    )
                            d_u = np.hypot(br_r - u["r"], br_c - u["c"]) / max(u["speed_cells_per_tick"], 1.0)
                            u_score = 0.45 * (leverage / max(float(leverage.max()), 1.0)) - d_u
                            for idx in np.argsort(-u_score)[:6]:
                                key = (int(br_r[idx]), int(br_c[idx]))
                                if all(max(abs(key[0] - pr), abs(key[1] - pc)) >= 2 for pr, pc in cand_map) or len(cand_map) < 6:
                                    cand_map[key] = max(cand_map.get(key, 0.0), float(leverage[idx]))

                        cands = list(cand_map.keys())
                        cand_lev = [cand_map[k] for k in cands]
                        max_lev = max(cand_lev) if cand_lev else 1.0
                        cost = np.zeros((len(ready_units), len(cands)), dtype=np.float32)
                        for ui, u in enumerate(ready_units):
                            for ci, (tr, tc) in enumerate(cands):
                                travel_ticks = np.hypot(tr - u["r"], tc - u["c"]) / max(u["speed_cells_per_tick"], 1.0)
                                norm_lev = cand_lev[ci] / max(max_lev, 1e-6)
                                hyst = -0.35 if u["target"] == (tr, tc) else 0.0
                                cost[ui, ci] = travel_ticks - 0.55 * norm_lev + hyst

                        r_ind, c_ind = linear_sum_assignment(cost)
                        for ui, ci in zip(r_ind, c_ind):
                            assigned_targets[ready_units[ui]["id"]] = cands[ci]
                            ready_units[ui]["target"] = cands[ci]

                    claimed = set()
                    for u in ready_units:
                        if strategy == "greedy":
                            dists = np.hypot(burning_rc[:, 0] - u["r"], burning_rc[:, 1] - u["c"])
                            order = np.argsort(dists)
                            target = None
                            for idx in order[:12]:
                                key = (int(burning_rc[idx, 0]), int(burning_rc[idx, 1]))
                                if key not in claimed:
                                    target = key
                                    claimed.add(key)
                                    break
                        else:
                            target = assigned_targets.get(u["id"])
                        if target is None:
                            continue

                        tr, tc = target
                        d = float(np.hypot(tr - u["r"], tc - u["c"]))
                        step_d = min(d, u["speed_cells_per_tick"])
                        if d > 1e-3:
                            u["r"] += (tr - u["r"]) * (step_d / d)
                            u["c"] += (tc - u["c"]) * (step_d / d)
                            u["dist_km"] += step_d * 0.1

                        if np.hypot(tr - u["r"], tc - u["c"]) <= 1.5 and st[tr, tc] == 1:
                            # Suppress cell + immediate flank if capacity allows
                            sup = 0
                            for ar in range(max(0, tr - 1), min(N_ROWS, tr + 2)):
                                for ac in range(max(0, tc - 1), min(N_COLS, tc + 2)):
                                    if st[ar, ac] == 1 and u["remaining"] > 0:
                                        st[ar, ac] = 2
                                        life[ar, ac] = 0
                                        u["remaining"] -= 1
                                        u["extinguished"] += 1
                                        sup += 1
                            if strategy == "optimised_mas" and sup > 0 and len(action_log) < 120:
                                action_log.append({
                                    "scenario_id": scenario_id,
                                    "step": step,
                                    "unit_id": u["id"],
                                    "target_cell": rc_to_cell_id(tr, tc),
                                    "cells_suppressed": sup,
                                    "remaining_capacity": u["remaining"],
                                    "strategy": strategy,
                                })
                            if u["remaining"] <= 0:
                                u["cooldown"] = u["cooldown_ticks"]

            # Fire step
            burn = (st == 1)
            if not np.any(burn):
                containment_tick = step
                break
            probs = _precompute_neighbor_probs(terrain, model, ws, prob_scale=prob_scale)
            stay = np.ones((N_ROWS, N_COLS), dtype=np.float32)
            for ni, (dr, dc, _) in enumerate(NEIGHBORS):
                sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
                sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
                dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
                dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)
                sb = burn[sr0:sr1, sc0:sc1]
                if not np.any(sb):
                    continue
                stay[dr0:dr1, dc0:dc1] *= np.where(sb, 1.0 - probs[ni], 1.0)
            ign = (rng.random((N_ROWS, N_COLS)) < (1.0 - stay)) & (st == 0) & burnable
            life[burn] -= 1
            st[burn & (life <= 0)] = 2
            st[ign] = 1
            life[ign] = burn_life

        burned_ha = int((st > 0).sum())
        total_dist_km = round(sum(u["dist_km"] for u in units), 2)
        total_sup = int(sum(u["extinguished"] for u in units))
        results[strategy] = {
            "burned_area_ha": burned_ha,
            "containment_time_min": (containment_tick or max_ticks) * 10,
            "contained": containment_tick is not None,
            "unit_travel_km": total_dist_km,
            "cells_suppressed": total_sup,
        }

    base_ha = max(results["none"]["burned_area_ha"], 1)
    greedy_ha = max(results["greedy"]["burned_area_ha"], 1)
    opt_ha = results["optimised_mas"]["burned_area_ha"]
    return {
        "scenario_id": scenario_id,
        "strategies": results,
        "improvements": {
            "reduction_vs_none_pct": round(100.0 * (base_ha - opt_ha) / base_ha, 2),
            "reduction_vs_greedy_pct": round(100.0 * (greedy_ha - opt_ha) / greedy_ha, 2),
            "hectares_saved_vs_none": base_ha - opt_ha,
        },
        "action_log": action_log,
    }


def run_full_blackout_pipeline(n_ensemble: int = 36) -> dict:
    terrain, terrain_audit = load_and_clean_terrain()
    model, model_report = train_transition_model()
    wp, weather_audit = clean_weather_packets()
    tp, thermal_audit = clean_thermal_packets()
    cal_truth = pd.read_csv(BLACKOUT_DIR / "calibration_truth.csv")
    checkpoints = pd.read_csv(BLACKOUT_DIR / "checkpoints.csv")
    resources = pd.read_csv(BLACKOUT_DIR / "core_reference" / "resources.csv")

    fit_cutoffs = (18, 30, 42)
    holdout_cutoffs = (54, 66)

    sensor_stats = calibrate_sensor_likelihood(tp, cal_truth, fit_cutoffs=fit_cutoffs)
    wp_cal = wp[wp["scenario_id"] == "CAL01"]
    tp_cal = tp[tp["scenario_id"] == "CAL01"]

    burn_life, prob_scale = _tune_burn_life_and_scale(
        terrain, model, wp_cal, tp_cal, cal_truth, sensor_stats, fit_cutoffs=fit_cutoffs
    )

    cell_ids = [rc_to_cell_id(r, c) for r in range(N_ROWS) for c in range(N_COLS)]
    cal_rows = []
    blind_rows = []
    cal_metrics = {"physics_only": {}, "hybrid_assimilated": {}, "naive_thermal": {}}
    dashboard_payload = {"scenarios": {}, "terrain": {
        "elevation": np.round(terrain["elev"], 1).tolist(),
        "slope_deg": np.round(terrain["slope_deg"], 1).tolist(),
        "fuel": np.round(terrain["fuel"], 2).tolist(),
        "moisture": np.round(terrain["moist"], 2).tolist(),
        "burnable": terrain["burnable"].astype(int).tolist(),
    }}

    for sid in ("CAL01", "BLIND01", "BLIND02"):
        wp_s = wp[wp["scenario_id"] == sid]
        tp_s = tp[tp["scenario_id"] == sid]
        cuts = sorted(checkpoints[checkpoints["scenario_id"] == sid]["cutoff_step"].astype(int).tolist())
        scen_dash = {"checkpoints": {}, "wind_timeline": reconstruct_causal_wind(wp_s, 72, 72)}

        for cs in cuts:
            wind_traj = reconstruct_causal_wind(wp_s, cs, cs + 7)
            hyb = run_scenario_checkpoint(
                terrain, model, wind_traj, tp_s, sensor_stats,
                cutoff_step=cs, burn_life=burn_life, n_ensemble=n_ensemble,
                assimilate=True, seed=42, prob_scale=prob_scale,
            )

            # Save compact dashboard grids (rounded to 2 decimals for tiny fast JSON)
            cp_entry = {
                "cutoff_step": cs,
                "cutoff_minute": cs * 10,
                "wind_at_cutoff": hyb["wind_at_cutoff"],
                "p_burning_now": np.round(hyb["p_burning_now"], 2).tolist(),
                "p_affected_now": np.round(hyb["p_affected_now"], 2).tolist(),
                "p_new_affected_3": np.round(hyb["p_new_affected_3"], 2).tolist(),
                "p_new_affected_6": np.round(hyb["p_new_affected_6"], 2).tolist(),
                "uncertainty": np.round(hyb["uncertainty"], 2).tolist(),
                "sensor_disagreement": np.round(hyb["sensor_disagreement"], 2).tolist(),
                "obs_coverage": np.round(hyb["obs_coverage"], 2).tolist(),
                "expected_burning_cells": round(float(hyb["p_burning_now"].sum()), 1),
                "expected_affected_cells": round(float(hyb["p_affected_now"].sum()), 1),
                "expected_new3_cells": round(float(hyb["p_new_affected_3"].sum()), 1),
                "expected_new6_cells": round(float(hyb["p_new_affected_6"].sum()), 1),
                "obs_coverage_pct": round(100.0 * float((hyb["obs_count"] > 0).sum()) / 4096.0, 1),
            }

            if sid == "CAL01":
                phys = run_scenario_checkpoint(
                    terrain, model, wind_traj, tp_s, sensor_stats,
                    cutoff_step=cs, burn_life=burn_life, n_ensemble=max(20, n_ensemble // 2),
                    assimilate=False, seed=42, prob_scale=prob_scale,
                )
                g = cal_truth[cal_truth["cutoff_step"] == cs].copy()
                g["idx"] = g["cell_id"].str[1:].astype(int)
                g = g.sort_values("idx").reset_index(drop=True)

                # Naive thermal baseline: latest available packet normalized
                naive = np.zeros(4096, dtype=np.float32)
                avail_sub = tp_s[(tp_s["available_step"] <= cs) & (tp_s["event_step"] <= cs) & tp_s["val"].notna()]
                if len(avail_sub):
                    lat_sub = avail_sub.sort_values("event_step").groupby("cell_id")["val"].last()
                    for cid, v in lat_sub.items():
                        naive[int(cid[1:])] = float(np.clip(v, 0, 1))
                naive[~terrain["burnable"].ravel()] = 0.0

                cal_metrics["naive_thermal"][str(cs)] = {
                    "burning_now": _score_predictions(g["burning_now"].values, naive),
                    "affected_now": _score_predictions(g["affected_now"].values, naive),
                }
                cal_metrics["physics_only"][str(cs)] = {
                    t: _score_predictions(g[t].values, phys[f"p_{t}"].ravel())
                    for t in ("burning_now", "affected_now", "new_affected_3", "new_affected_6")
                }
                cal_metrics["hybrid_assimilated"][str(cs)] = {
                    t: _score_predictions(g[t].values, hyb[f"p_{t}"].ravel())
                    for t in ("burning_now", "affected_now", "new_affected_3", "new_affected_6")
                }
                cp_entry["truth_burning"] = g["burning_now"].values.astype(int).reshape(64, 64).tolist()
                cp_entry["truth_affected"] = g["affected_now"].values.astype(int).reshape(64, 64).tolist()
                cp_entry["truth_counts"] = {
                    "burning": int(g["burning_now"].sum()),
                    "affected": int(g["affected_now"].sum()),
                    "new3": int(g["new_affected_3"].sum()),
                    "new6": int(g["new_affected_6"].sum()),
                }

                for i in range(4096):
                    cal_rows.append((
                        sid, cs, cell_ids[i],
                        round(float(hyb["p_burning_now"].ravel()[i]), 5),
                        round(float(hyb["p_affected_now"].ravel()[i]), 5),
                        round(float(hyb["p_new_affected_3"].ravel()[i]), 5),
                        round(float(hyb["p_new_affected_6"].ravel()[i]), 5),
                    ))
            else:
                for i in range(4096):
                    blind_rows.append((
                        sid, cs, cell_ids[i],
                        round(float(hyb["p_burning_now"].ravel()[i]), 5),
                        round(float(hyb["p_affected_now"].ravel()[i]), 5),
                        round(float(hyb["p_new_affected_3"].ravel()[i]), 5),
                        round(float(hyb["p_new_affected_6"].ravel()[i]), 5),
                    ))

            scen_dash["checkpoints"][str(cs)] = cp_entry
        dashboard_payload["scenarios"][sid] = scen_dash

    # Save official blind & cal01 submission CSVs
    cols = ["scenario_id", "cutoff_step", "cell_id", "p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"]
    pd.DataFrame(cal_rows, columns=cols).to_csv(BLACKOUT_CAL_PRED_PATH, index=False)
    pd.DataFrame(blind_rows, columns=cols).to_csv(BLACKOUT_PRED_PATH, index=False)

    # Aggregate CAL01 metrics cleanly split into Fit ([18,30,42]), Out-of-Sample Holdout ([54,66]), and All 5
    def _agg_subset(cs_list: tuple[int, ...] | list[int]) -> dict:
        out = {}
        for mode_name in ("physics_only", "hybrid_assimilated"):
            out[mode_name] = {}
            for tgt in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
                out[mode_name][tgt] = {
                    k: round(float(np.mean([cal_metrics[mode_name][str(cs)][tgt][k] for cs in cs_list])), 5)
                    for k in ("brier", "log_loss", "roc_auc", "area_mae_cells")
                }
        return out

    agg_summary = _agg_subset([18, 30, 42, 54, 66])
    fit_summary = _agg_subset(fit_cutoffs)
    holdout_summary = _agg_subset(holdout_cutoffs)

    # 6-Unit Containment Benchmark:
    #  (a) Initial-response t=0 (optimistic best-case before t=24 wind shift)
    #  (b) Mid-fire delayed-response t=18 with STRICTLY CAUSAL step-by-step wind estimates!
    containment = {}
    containment_midfire_causal = {}
    all_actions = []
    for sid in ("CAL01", "BLIND01", "BLIND02"):
        wt = dashboard_payload["scenarios"][sid]["wind_timeline"]
        wp_s = wp[wp["scenario_id"] == sid]
        causal_ws = [reconstruct_causal_wind(wp_s, s, s)[-1] for s in range(73)]
        cres = run_six_unit_containment_benchmark(
            terrain, model, wt, resources, scenario_id=sid, burn_life=burn_life, prob_scale=prob_scale,
            start_intervention_step=0, causal_wind_by_step=causal_ws,
        )
        containment[sid] = {k: v for k, v in cres.items() if k != "action_log"}
        c_mid = run_six_unit_containment_benchmark(
            terrain, model, wt, resources, scenario_id=sid, burn_life=burn_life, prob_scale=prob_scale,
            start_intervention_step=18, causal_wind_by_step=causal_ws,
        )
        containment_midfire_causal[sid] = {k: v for k, v in c_mid.items() if k != "action_log"}
        all_actions.extend(c_mid["action_log"])
    pd.DataFrame(all_actions).to_csv(BLACKOUT_CONTAIN_PATH, index=False)

    report = {
        "calibrated_params": {
            "burn_life_ticks": burn_life,
            "spread_prob_scale": prob_scale,
            "wind_formula": "to=(-sin(from_deg), -cos(from_deg))",
            "cal01_fit_cutoffs": list(fit_cutoffs),
            "cal01_holdout_cutoffs": list(holdout_cutoffs),
            "thermal_upper_bound": 1.0,
        },
        "data_audit": {
            "terrain": terrain_audit,
            "weather_packets": weather_audit,
            "thermal_packets": thermal_audit,
        },
        "transition_model": model_report,
        "sensor_reliability": sensor_stats,
        "cal01_aggregate": agg_summary,
        "cal01_fit_18_30_42": fit_summary,
        "cal01_holdout_54_66": holdout_summary,
        "cal01_by_checkpoint": cal_metrics,
        "six_unit_containment": containment,
        "six_unit_containment_midfire_t18_causal": containment_midfire_causal,
        "exports": {
            "blind_predictions_csv": str(BLACKOUT_PRED_PATH.relative_to(config.BASE_DIR)),
            "blind_rows": len(blind_rows),
            "cal01_predictions_csv": str(BLACKOUT_CAL_PRED_PATH.relative_to(config.BASE_DIR)),
            "containment_plan_csv": str(BLACKOUT_CONTAIN_PATH.relative_to(config.BASE_DIR)),
        },
    }
    BLACKOUT_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    dashboard_payload["report"] = {
        "calibrated_params": report["calibrated_params"],
        "data_audit": report["data_audit"],
        "transition_model": report["transition_model"],
        "sensor_reliability": report["sensor_reliability"],
        "cal01_aggregate": report["cal01_aggregate"],
        "cal01_fit_18_30_42": report["cal01_fit_18_30_42"],
        "cal01_holdout_54_66": report["cal01_holdout_54_66"],
        "six_unit_containment": report["six_unit_containment"],
        "six_unit_containment_midfire_t18_causal": report["six_unit_containment_midfire_t18_causal"],
    }
    BLACKOUT_DASH_CACHE.write_text(json.dumps(dashboard_payload), encoding="utf-8")

    # Persist execution record in real SQLite database
    from core.db import FirelineDB
    db = FirelineDB()
    db.record_blackout_run(
        run_id="official_blackout_v3_holdout",
        params=report["calibrated_params"],
        metrics={"holdout_54_66": holdout_summary, "fit_18_30_42": fit_summary},
        blind_rows=len(blind_rows),
        cal01_rows=len(cal_rows),
    )
    db.log_audit("run_blackout_pipeline", "core/blackout_pipeline.py", "ok", f"blind_rows={len(blind_rows)}")
    return report


def run_stage2_preprocessing(
    data_dir: Path = BLACKOUT_DIR,
    out_dir: Path = BLACKOUT_PROCESSED_DIR,
    reports_dir: Path | None = None,
) -> dict:
    """Stage 2 Complete Entrypoint:
    Preprocesses all 10 official datasets reproducibly (raw CSVs untouched),
    exports clean terrain arrays & harmonized tabular outputs under data/blackout/processed/,
    and writes the 8-column Stage 2D summary CSV to reports/data_quality_report.csv.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = reports_dir if reports_dir is not None else (config.BASE_DIR / "reports")
    rep_dir.mkdir(parents=True, exist_ok=True)

    terrain, t_audit = load_and_clean_terrain(data_dir)
    cw, cw_audit = clean_core_weather(data_dir)
    ht, ht_audit = clean_historical_transitions(data_dir)
    wp, wp_audit = clean_weather_packets(data_dir)
    tp, tp_audit = clean_thermal_packets(data_dir)

    # Save clean 64x64 terrain arrays & tabular exports (zero NaNs in grid arrays)
    np_exports = {
        "elevation.npy": terrain["elev"],
        "fuel.npy": terrain["fuel"],
        "moisture.npy": terrain["moist"],
        "dz_dr.npy": terrain["dz_dr"],
        "dz_dc.npy": terrain["dz_dc"],
        "slope_rad.npy": terrain["slope_rad"],
        "slope_deg.npy": terrain["slope_deg"],
        "aspect_sin.npy": terrain["aspect_sin"],
        "aspect_cos.npy": terrain["aspect_cos"],
        "fuel_dryness.npy": terrain["fuel_dryness"],
        "land_cover_code.npy": terrain["land_cover_code"],
        "burnable.npy": terrain["burnable"].astype(np.int8),
        "fuel_missing_mask.npy": terrain["fuel_missing_mask"],
        "moisture_missing_mask.npy": terrain["moisture_missing_mask"],
    }
    for fname, arr in np_exports.items():
        np.save(out_dir / fname, arr)

    terrain["df"].to_csv(out_dir / "terrain_clean.csv", index=False)
    cw.to_csv(out_dir / "weather_reference_clean.csv", index=False)
    ht.to_csv(out_dir / "historical_transitions_clean.csv", index=False)
    wp.to_csv(out_dir / "weather_packets_clean.csv", index=False)
    tp.to_csv(out_dir / "thermal_packets_clean.csv", index=False)

    # Exact Stage 2D 8-column Data Quality Report across ALL 10 official datasets
    tp_raw = pd.read_csv(data_dir / "thermal_packets.csv").drop_duplicates("packet_id")
    tp_nan_raw = int(tp_raw["thermal_value"].isna().sum())
    tp_inv_raw = int(tp_audit["invalid_or_missing_values_rejected"] - tp_nan_raw)

    wp_raw = pd.read_csv(data_dir / "weather_packets.csv").drop_duplicates("packet_id")
    wp_nan_cells = int(wp_raw[["wind_speed", "wind_from_deg", "temp_c", "humidity_pct"]].isna().sum().sum())
    wp_spd_tmp = np.where(wp_raw["speed_unit"].str.lower() == "km/h", wp_raw["wind_speed"] / 3.6, wp_raw["wind_speed"])
    wp_inv_cells = int(
        ((wp_raw["wind_speed"].notna()) & ((wp_spd_tmp < 0) | (wp_spd_tmp > 35))).sum()
        + ((wp_raw["wind_from_deg"].notna()) & ((wp_raw["wind_from_deg"] < 0) | (wp_raw["wind_from_deg"] > 360))).sum()
        + ((wp_raw["temp_c"].notna()) & ((wp_raw["temp_c"] < -10) | (wp_raw["temp_c"] > 60))).sum()
        + ((wp_raw["humidity_pct"].notna()) & ((wp_raw["humidity_pct"] < 0) | (wp_raw["humidity_pct"] > 100))).sum()
    )
    wp_rows_without_valid_wind = int(len(wp) - wp_audit["valid_wind_vector_rows"])

    dq_rows = [
        {
            "data_source": "core_reference/terrain.csv",
            "total_rows": t_audit["raw_rows"],
            "duplicate_rows": t_audit["duplicates_removed"],
            "missing_values": t_audit["moisture_nans_imputed"],
            "invalid_values": t_audit["fuel_sentinels_cleaned"] + t_audit["moisture_sentinels_cleaned"],
            "unit_conversions": t_audit["elevation_ft_converted"],
            "rejected_observations": t_audit["fuel_sentinels_cleaned"] + t_audit["moisture_sentinels_cleaned"],
            "valid_observations": t_audit["clean_cells"],
        },
        {
            "data_source": "core_reference/weather.csv",
            "total_rows": cw_audit["raw_rows"],
            "duplicate_rows": cw_audit["duplicates_removed"],
            "missing_values": cw_audit["missing_speed_rows"],
            "invalid_values": cw_audit["invalid_speed_rejected"] + cw_audit["invalid_dir_rejected"] + cw_audit["invalid_temp_rejected"] + cw_audit["invalid_hum_rejected"],
            "unit_conversions": cw_audit["kmh_converted_to_ms"],
            "rejected_observations": cw_audit["unique_rows"] - cw_audit["valid_rows"],
            "valid_observations": cw_audit["valid_rows"],
        },
        {
            "data_source": "core_reference/historical_transitions.csv",
            "total_rows": ht_audit["raw_rows"],
            "duplicate_rows": ht_audit["duplicates_removed"],
            "missing_values": ht_audit["moisture_nans_imputed"],
            "invalid_values": 0,
            "unit_conversions": 0,
            "rejected_observations": 0,
            "valid_observations": ht_audit["valid_rows"],
        },
        {
            "data_source": "thermal_packets.csv",
            "total_rows": tp_audit["raw_rows"],
            "duplicate_rows": tp_audit["duplicates_removed"],
            "missing_values": tp_nan_raw,
            "invalid_values": tp_inv_raw,
            "unit_conversions": tp_audit["pct_converted_to_fraction"],
            "rejected_observations": tp_audit["invalid_or_missing_values_rejected"],
            "valid_observations": tp_audit["valid_packets"],
        },
        {
            "data_source": "weather_packets.csv",
            "total_rows": wp_audit["raw_rows"],
            "duplicate_rows": wp_audit["duplicates_removed"],
            "missing_values": wp_nan_cells,
            "invalid_values": wp_inv_cells,
            "unit_conversions": wp_audit["kmh_converted_to_ms"],
            "rejected_observations": wp_rows_without_valid_wind,
            "valid_observations": wp_audit["valid_wind_vector_rows"],
        },
    ]

    for rel in ("core_reference/resources.csv", "scenario_catalog.csv", "sensor_sources.csv", "checkpoints.csv", "calibration_truth.csv"):
        df_m = pd.read_csv(data_dir / rel)
        dq_rows.append({
            "data_source": rel,
            "total_rows": len(df_m),
            "duplicate_rows": int(df_m.duplicated().sum()),
            "missing_values": int(df_m.isna().sum().sum()),
            "invalid_values": 0,
            "unit_conversions": 0,
            "rejected_observations": 0,
            "valid_observations": len(df_m),
        })

    dq_df = pd.DataFrame(dq_rows)
    dq_df.to_csv(rep_dir / "data_quality_report.csv", index=False)

    summary = {
        "processed_dir": str(out_dir),
        "data_quality_csv": str(rep_dir / "data_quality_report.csv"),
        "terrain": t_audit,
        "core_weather": cw_audit,
        "historical_transitions": ht_audit,
        "weather_packets": wp_audit,
        "thermal_packets": tp_audit,
    }
    (out_dir / "stage2_preprocessing_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    rep = run_full_blackout_pipeline(n_ensemble=36)
    print(json.dumps({
        "params": rep["calibrated_params"],
        "cal01_aggregate": rep["cal01_aggregate"],
        "six_unit_containment": rep["six_unit_containment"],
        "exports": rep["exports"],
    }, indent=2))
