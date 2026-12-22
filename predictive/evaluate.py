"""Stage 4 Evaluation, Calibration Audit, Holdout Comparison & Red-Team Validation.

Generates all 6 required Stage 4 deliverables under fireline_system/reports/:
  - stage4_dataset_and_feature_audit.json
  - stage4_model_comparison.json
  - stage4_calibration_report.json
  - stage4_holdout_validation.json
  - stage4_redteam_report.json
  - stage4_summary.md

Strict non-leakage rules:
  - Holdout CAL01 [54, 66] is NEVER used for model, feature, threshold, or calibration selection.
  - Blind scenarios BLIND01 / BLIND02 generate only unsupervised causal forecasts; zero blind accuracy claims.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.ndimage import maximum_filter

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    N_COLS,
    N_ROWS,
    calibrate_sensor_likelihood,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
    reconstruct_causal_wind,
    run_scenario_checkpoint,
    train_transition_model,
)
from state_estimation.state_estimator import HiddenStateEstimator
from predictive.engine import (
    ENGINE_VERSION,
    PREDICTIVE_MODEL_DIR,
    TARGETS,
    TARGET_HORIZONS,
    PredictiveEngine,
    score_target_metrics,
    select_threshold_from_oof,
    target_artifact_path,
    train_all_stage4_models,
)
from predictive.features import (
    STAGE4_FEATURE_COLS,
    STAGE4_FEATURE_SCHEMA,
    build_stage4_checkpoint_features,
)
from predictive.transition_model import TRANSITION_FEATURES, TRANSITION_MODEL_PATH

REPORTS_DIR = config.BASE_DIR / "reports"


def simple_persistence_baselines(feat_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Causal non-ML persistence / local sensor baselines aligned across all 4 targets.

    - burning_now: clipped raw recent thermal_mean (0 if missing)
    - affected_now: clipped cumulative hist_peak_thermal (0 if missing)
    - new_affected_3: unburned burnable edge cells adjacent (3x3) to recent hot detections
    - new_affected_6: unburned burnable cells within 5x5 of recent hot detections (>= new3)
    """
    n_ck = len(feat_df) // (N_ROWS * N_COLS)
    burnable = feat_df["burnable"].to_numpy(dtype=bool)
    p_burn = np.where(burnable, np.clip(np.nan_to_num(feat_df["thermal_mean"].to_numpy(dtype=np.float32), nan=0.0), 0.0, 1.0), 0.0)
    p_aff = np.where(burnable, np.clip(np.nan_to_num(feat_df["hist_peak_thermal"].to_numpy(dtype=np.float32), nan=0.0), 0.0, 1.0), 0.0)
    p_aff = np.maximum(p_aff, p_burn)

    new3_all = np.zeros(len(feat_df), dtype=np.float32)
    new6_all = np.zeros(len(feat_df), dtype=np.float32)
    for k in range(n_ck):
        s, e = k * N_ROWS * N_COLS, (k + 1) * N_ROWS * N_COLS
        b_grid = p_burn[s:e].reshape(N_ROWS, N_COLS)
        a_grid = p_aff[s:e].reshape(N_ROWS, N_COLS)
        m_burnable = burnable[s:e].reshape(N_ROWS, N_COLS)
        unaff = np.clip(1.0 - a_grid, 0.0, 1.0)
        n3 = np.where(m_burnable, np.clip(0.35 * maximum_filter(b_grid, size=3, mode="constant") * unaff, 0.0, 1.0), 0.0)
        n6 = np.where(m_burnable, np.clip(0.45 * maximum_filter(b_grid, size=5, mode="constant") * unaff, 0.0, 1.0), 0.0)
        new3_all[s:e] = n3.ravel()
        new6_all[s:e] = np.maximum(n6, n3).ravel()

    return {
        "burning_now": p_burn.astype(np.float32),
        "affected_now": p_aff.astype(np.float32),
        "new_affected_3": new3_all,
        "new_affected_6": new6_all,
    }


def physics_only_baseline_predictions(
    terrain: dict,
    wp_cal: pd.DataFrame,
    tp_cal: pd.DataFrame,
    sensor_stats: dict,
    cutoffs: tuple[int, ...],
    burn_life: int = 7,
    prob_scale: float = 0.88,
) -> dict[str, np.ndarray]:
    """Runs core/blackout_pipeline.py physics-only baseline (assimilate=False) across CAL01 cutoffs."""
    trans_lr, _ = train_transition_model()
    out = {t: [] for t in TARGETS}
    for cs in cutoffs:
        w_traj = reconstruct_causal_wind(wp_cal, cutoff_step=cs, max_step=cs + 7)
        res = run_scenario_checkpoint(
            terrain, trans_lr, w_traj, tp_cal, sensor_stats,
            cutoff_step=cs, burn_life=burn_life, n_ensemble=36,
            assimilate=False, seed=42, prob_scale=prob_scale,
        )
        for tgt in TARGETS:
            out[tgt].append(res[f"p_{tgt}"].ravel())
    return {t: np.concatenate(v).astype(np.float32) for t, v in out.items()}


def _build_dataset_and_feature_audit(
    data_dir: Path,
    cal_truth: pd.DataFrame,
    fit_df: pd.DataFrame,
    hold_df: pd.DataFrame,
    trans_audit: dict,
) -> dict:
    checkpoints = pd.read_csv(data_dir / "checkpoints.csv")
    sc_cat = pd.read_csv(data_dir / "scenario_catalog.csv")
    last_truth_step = int(sc_cat.loc[sc_cat["scenario_id"] == "CAL01", "last_truth_step"].iloc[0])

    fit_pos = {t: {"count": int(fit_df[t].sum()), "prevalence": round(float(fit_df[t].mean()), 5)} for t in TARGETS}
    hold_pos = {t: {"count": int(hold_df[t].sum()), "prevalence": round(float(hold_df[t].mean()), 5)} for t in TARGETS}

    disjoint_checks = {
        "overlap_affected_now_and_new_affected_3": int(((cal_truth["affected_now"] == 1) & (cal_truth["new_affected_3"] == 1)).sum()),
        "overlap_affected_now_and_new_affected_6": int(((cal_truth["affected_now"] == 1) & (cal_truth["new_affected_6"] == 1)).sum()),
        "new_affected_3_exceeds_6_violations": int(((cal_truth["new_affected_3"] == 1) & (cal_truth["new_affected_6"] == 0)).sum()),
        "burning_exceeds_affected_violations": int(((cal_truth["burning_now"] == 1) & (cal_truth["affected_now"] == 0)).sum()),
        "non_burnable_positive_violations": int((cal_truth.loc[cal_truth["burnable"] == 0, list(TARGETS)].to_numpy() != 0).sum()),
    }

    horizon_validity = {
        str(int(row["cutoff_step"])): {
            "cutoff_step": int(row["cutoff_step"]),
            "h3_end_step": int(row["cutoff_step"] + 3),
            "h6_end_step": int(row["cutoff_step"] + 6),
            "last_truth_step": last_truth_step,
            "h3_valid": bool(int(row["cutoff_step"] + 3) <= last_truth_step),
            "h6_valid": bool(int(row["cutoff_step"] + 6) <= last_truth_step),
        }
        for _, row in checkpoints[checkpoints["scenario_id"] == "CAL01"].iterrows()
    }

    feat_stats = {}
    for col in STAGE4_FEATURE_COLS:
        meta = dict(STAGE4_FEATURE_SCHEMA[col])
        f_vals = pd.to_numeric(fit_df[col], errors="coerce")
        h_vals = pd.to_numeric(hold_df[col], errors="coerce")
        feat_stats[col] = {
            **meta,
            "fit_null_pct": round(float(100.0 * f_vals.isna().mean()), 2),
            "hold_null_pct": round(float(100.0 * h_vals.isna().mean()), 2),
            "fit_min": round(float(f_vals.min()), 4) if f_vals.notna().any() else None,
            "fit_median": round(float(f_vals.median()), 4) if f_vals.notna().any() else None,
            "fit_max": round(float(f_vals.max()), 4) if f_vals.notna().any() else None,
            "hold_median": round(float(h_vals.median()), 4) if h_vals.notna().any() else None,
        }

    official_hashes = {
        rel: hashlib.sha256((data_dir / rel).read_bytes()).hexdigest()
        for rel in (
            "core_reference/terrain.csv",
            "core_reference/weather.csv",
            "core_reference/historical_transitions.csv",
            "core_reference/resources.csv",
            "scenario_catalog.csv",
            "sensor_sources.csv",
            "checkpoints.csv",
            "calibration_truth.csv",
            "thermal_packets.csv",
            "weather_packets.csv",
        )
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "grid_spec": {"rows": N_ROWS, "cols": N_COLS, "cell_size_m": config.CELL_SIZE_M, "interval_min": config.DT_MINUTES},
        "model_a_dataset": {
            "source": "calibration_truth.csv",
            "fit_cutoffs": [18, 30, 42],
            "fit_rows": int(len(fit_df)),
            "fit_target_prevalence": fit_pos,
            "holdout_cutoffs": [54, 66],
            "holdout_rows": int(len(hold_df)),
            "holdout_target_prevalence": hold_pos,
            "target_invariants_verified": disjoint_checks,
            "horizon_ground_truth_validity": horizon_validity,
        },
        "model_b_dataset": trans_audit,
        "anti_leakage_excluded_columns": ["scenario_id", "cutoff_step", "row", "col", "dist_c2015_cells", "raw_observation_age", "global_checkpoint_scalar_weather"],
        "stage4_feature_count": len(STAGE4_FEATURE_COLS),
        "stage4_features": feat_stats,
        "official_csv_sha256": official_hashes,
    }


def _evaluate_all_slices(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    thr: float,
    meta_df: pd.DataFrame,
    target: str,
) -> dict:
    obs_m = meta_df["coverage_flag"].to_numpy(dtype=int) == 1
    unobs_m = ~obs_m
    low_rel_m = meta_df["observation_reliability"].to_numpy(dtype=float) < 0.25
    high_disag_m = meta_df["sensor_disagreement"].to_numpy(dtype=float) > 0.20
    burnable_m = meta_df["burnable"].to_numpy(dtype=int) == 1

    slices = {
        "all_eligible_cells": score_target_metrics(y_true, p_pred, thr),
        "burnable_cells_only": score_target_metrics(y_true[burnable_m], p_pred[burnable_m], thr),
        "observed_cells": score_target_metrics(y_true[obs_m], p_pred[obs_m], thr),
        "unobserved_cells": score_target_metrics(y_true[unobs_m], p_pred[unobs_m], thr),
        "low_reliability_obs_lt_0_25": score_target_metrics(y_true[low_rel_m], p_pred[low_rel_m], thr),
        "high_disagreement_std_gt_0_20": (
            score_target_metrics(y_true[high_disag_m], p_pred[high_disag_m], thr)
            if int(high_disag_m.sum()) > 0
            else {"n": 0, "note": "No cells exceeded sensor_disagreement > 0.20 in holdout checkpoints."}
        ),
    }
    if target in ("new_affected_3", "new_affected_6"):
        frontier_m = burnable_m & (meta_df["affected_now"].to_numpy(dtype=int) == 0)
        slices["unburned_burnable_frontier_only"] = score_target_metrics(y_true[frontier_m], p_pred[frontier_m], thr)
    return slices


def run_stage4_redteam_suite(
    engine: PredictiveEngine,
    state_estimator: HiddenStateEstimator,
    terrain: dict,
    tp_clean: pd.DataFrame,
    wp_clean: pd.DataFrame,
    cal_truth: pd.DataFrame,
    hold_feats: pd.DataFrame,
) -> dict:
    """Executes all 9 Stage 4 Red-Team stress tests + causal invariance proofs."""
    sw = state_estimator.source_weights
    tb = engine.transition_bundle

    # Helper to construct clean synthetic thermal packets at cutoff=30
    def _mk_tp(sid: str, cid: str, val: float, src: str = "DRONE_A", ev: int = 30, av: int = 30, pid: str = "P"):
        idx = int(cid[1:])
        return {
            "scenario_id": sid, "packet_id": f"{pid}_{cid}_{src}_{ev}_{av}",
            "source_id": src, "cell_id": cid, "event_step": ev, "available_step": av,
            "thermal_value": val, "thermal_unit": "fraction", "quality_hint": 0.90,
            "val": val, "row": idx // N_COLS, "col": idx % N_COLS,
        }

    # Test 1: Causal packet cutoff + future-packet corruption invariance across cutoffs 18, 30, 42, 54
    causality_results = {}
    for sid, cs in (("CAL01", 30), ("BLIND01", 30), ("BLIND01", 54), ("CAL01", 18)):
        base = engine.predict_checkpoint(sid, cs, tp_clean, wp_clean, terrain, state_estimator)

        tp_mut = tp_clean.copy()
        tf = (tp_mut["scenario_id"] == sid) & ((tp_mut["available_step"] > cs) | (tp_mut["event_step"] > cs))
        tp_mut.loc[tf, "val"] = 0.99
        tp_mut.loc[tf, "quality_hint"] = 1.0

        wp_mut = wp_clean.copy()
        wf = (wp_mut["scenario_id"] == sid) & ((wp_mut["available_step"] > cs) | (wp_mut["event_step"] > cs))
        wp_mut.loc[wf, "speed_ms"] = 33.0
        wp_mut.loc[wf, "wind_from_deg"] = 180.0

        mut = engine.predict_checkpoint(sid, cs, tp_mut, wp_mut, terrain, state_estimator)
        bit_eq = all(
            np.array_equal(base[f"p_{t}"], mut[f"p_{t}"])
            for t in TARGETS
        )
        causality_results[f"{sid}_t{cs}"] = {
            "future_thermal_corrupted": int(tf.sum()),
            "future_weather_corrupted": int(wf.sum()),
            "all_4_targets_bit_identical": bool(bit_eq),
        }

    # Test 2: Missing observation region (12x12 contiguous blackout inside hot fire ring + completely isolated far corner)
    p2_rows = []
    for r in range(22, 42):
        for c in range(22, 42):
            if 26 <= r <= 37 and 26 <= c <= 37:
                continue
            p2_rows.append(_mk_tp("RT_BLK", f"C{r*64+c:04d}", 0.90, "DRONE_A"))
    tp_blk = pd.DataFrame(p2_rows)
    wp_cal30 = wp_clean[wp_clean["scenario_id"] == "CAL01"].copy()
    wp_blk = wp_cal30.assign(scenario_id="RT_BLK")
    res_blk = engine.predict_checkpoint("RT_BLK", 30, tp_blk, wp_blk, terrain, state_estimator)
    border_cell_aff = float(res_blk["p_affected_now"][26, 30:35].mean())
    far_corner_burn = float(res_blk["p_burning_now"][2:10, 2:10].mean())
    far_corner_unc = float(res_blk["observation_uncertainty"][2:10, 2:10].mean())
    far_corner_rel = float(res_blk["observation_reliability"][2:10, 2:10].mean())

    # Test 3: Delayed sensor packets (av=34 invisible at t=30, visible at t=34)
    tp_del = pd.DataFrame([
        _mk_tp("RT_DEL", f"C{r*64+c:04d}", 0.92, "GROUND_A", ev=29, av=34, pid=f"D{r}_{c}")
        for r in range(30, 34) for c in range(30, 34)
    ])
    wp_del = wp_cal30.assign(scenario_id="RT_DEL")
    res_d30 = engine.predict_checkpoint("RT_DEL", 30, tp_del, wp_del, terrain, state_estimator)
    res_d34 = engine.predict_checkpoint("RT_DEL", 34, tp_del, wp_del, terrain, state_estimator)

    # Test 4: Contradictory sensor sources on 5x5 patch (DRONE_A=0.92 vs DRONE_B=0.10)
    c_rows = []
    for r in range(30, 35):
        for c in range(30, 35):
            cid = f"C{r*64+c:04d}"
            c_rows.append(_mk_tp("RT_CONF", cid, 0.92, "DRONE_A"))
            c_rows.append(_mk_tp("RT_CONF", cid, 0.10, "DRONE_B"))
    tp_conf = pd.DataFrame(c_rows)
    wp_conf = wp_cal30.assign(scenario_id="RT_CONF")
    res_conf = engine.predict_checkpoint("RT_CONF", 30, tp_conf, wp_conf, terrain, state_estimator)
    conf_patch_rel = float(res_conf["observation_reliability"][30:35, 30:35].mean())
    conf_patch_unc = float(res_conf["observation_uncertainty"][30:35, 30:35].mean())
    conf_patch_dis = float(res_conf["features"]["sensor_disagreement"].to_numpy().reshape(64, 64)[30:35, 30:35].mean())

    # Test 5: Sudden wind shift rotation test
    # Place active fire at (32, 32) patch and test wind_from=270 (blowing East: +dc) vs wind_from=90 (blowing West: -dc)
    fire_patch = pd.DataFrame([
        _mk_tp("RT_W", f"C{r*64+c:04d}", 0.92, "DRONE_A")
        for r in range(30, 35) for c in range(30, 35)
    ])
    wp_east = pd.DataFrame([{
        "scenario_id": "RT_W", "packet_id": "WE1", "station_id": "S00",
        "event_step": 30, "available_step": 30, "x_m": 3200.0, "y_m": 3200.0,
        "wind_speed": 14.0, "speed_unit": "m/s", "wind_from_deg": 270.0,  # -sin(270)=+1 East (+dc)
        "temp_c": 32.0, "humidity_pct": 25.0,
        "speed_ms": 14.0, "speed_missing": 0, "dir_missing": 0, "temp_missing": 0,
        "hum_missing": 0, "is_valid_wind_vector": 1, "station_row": 32.0, "station_col": 32.0,
    }])
    wp_west = wp_east.copy()
    wp_west["wind_from_deg"] = 90.0  # -sin(90)=-1 West (-dc)
    res_east = engine.predict_checkpoint("RT_W", 30, fire_patch, wp_east, terrain, state_estimator)
    res_west = engine.predict_checkpoint("RT_W", 30, fire_patch, wp_west, terrain, state_estimator)
    east_sector_when_east_wind = float(res_east["p_new_affected_6"][30:35, 36:41].mean())
    west_sector_when_east_wind = float(res_east["p_new_affected_6"][30:35, 24:29].mean())
    west_sector_when_west_wind = float(res_west["p_new_affected_6"][30:35, 24:29].mean())
    east_sector_when_west_wind = float(res_west["p_new_affected_6"][30:35, 36:41].mean())

    # Test 6: Low-moisture vs high-moisture conditions on identical fire perimeter
    terr_dry = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in terrain.items()}
    terr_wet = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in terrain.items()}
    terr_dry["moist"][:] = 0.08
    terr_dry["fuel_dryness"] = (terr_dry["fuel"] * (1.0 - terr_dry["moist"])).astype(np.float32)
    terr_wet["moist"][:] = 0.75
    terr_wet["fuel_dryness"] = (terr_wet["fuel"] * (1.0 - terr_wet["moist"])).astype(np.float32)
    res_dry = engine.predict_checkpoint("RT_W", 30, fire_patch, wp_east, terr_dry, state_estimator)
    res_wet = engine.predict_checkpoint("RT_W", 30, fire_patch, wp_east, terr_wet, state_estimator)

    # Test 7: Non-burnable rock terrain strictly zero even under max synthetic heat packets
    rock_cids = [f"C{idx:04d}" for idx in np.flatnonzero(~terrain["burnable"].ravel())]
    tp_rock = pd.DataFrame([_mk_tp("RT_ROCK", cid, 0.99, "DRONE_A") for cid in rock_cids])
    wp_rock = wp_cal30.assign(scenario_id="RT_ROCK")
    res_rock = engine.predict_checkpoint("RT_ROCK", 30, tp_rock, wp_rock, terrain, state_estimator)
    rock_max = max(float(res_rock[f"p_{t}"].ravel()[~terrain["burnable"].ravel()].max()) for t in TARGETS)

    # Test 8: Existing fire boundary vs already-burned interior semantics & horizon monotonicity
    # Verify on CAL01 holdout t=54 predictions: burned interior has MUCH lower new_affected_k than active unburned frontier
    hold54_f = hold_feats[hold_feats["cutoff_step"] == 54].copy()
    hold54_w = engine.predict_wide(hold54_f)
    interior_m = (hold54_w["p_affected_now"] > 0.85) & (hold54_w["burnable"] == 1)
    frontier_m = (hold54_w["p_affected_now"] < 0.35) & (hold54_f["nbr3_burn_max"].to_numpy() > 0.20) & (hold54_w["burnable"] == 1)
    horizon_mono_violations = int((hold54_w["p_new_affected_6"] < hold54_w["p_new_affected_3"] - 1e-6).sum())

    # Test 9: Multi-cutoff progression across CAL01 [18, 30, 42, 54, 66]
    tp_cal = tp_clean[tp_clean["scenario_id"] == "CAL01"]
    wp_cal = wp_clean[wp_clean["scenario_id"] == "CAL01"]
    cutoff_prog = {}
    for cs in (18, 30, 42, 54, 66):
        rp = engine.predict_checkpoint("CAL01", cs, tp_cal, wp_cal, terrain, state_estimator)
        cutoff_prog[str(cs)] = {
            "expected_burning": round(float(rp["p_burning_now"].sum()), 1),
            "expected_affected": round(float(rp["p_affected_now"].sum()), 1),
            "expected_new3": round(float(rp["p_new_affected_3"].sum()), 1),
            "expected_new6": round(float(rp["p_new_affected_6"].sum()), 1),
        }

    return {
        "1_causal_future_packet_corruption_invariance": causality_results,
        "2_missing_observation_regions": {
            "blackout_12x12_border_missing_mean_p_affected": round(border_cell_aff, 4),
            "far_isolated_unobserved_mean_p_burning": round(far_corner_burn, 5),
            "far_isolated_unobserved_mean_obs_reliability": round(far_corner_rel, 4),
            "far_isolated_unobserved_mean_obs_uncertainty": round(far_corner_unc, 4),
            "passed": bool(border_cell_aff > 0.30 and far_corner_burn < 0.05 and far_corner_unc > 0.90),
        },
        "3_delayed_sensor_packets": {
            "packet_av_34_at_cutoff_30_mean_burning": round(float(res_d30["p_burning_now"][30:34, 30:34].mean()), 5),
            "packet_av_34_at_cutoff_34_mean_burning": round(float(res_d34["p_burning_now"][30:34, 30:34].mean()), 5),
            "packet_av_34_at_cutoff_34_mean_affected": round(float(res_d34["p_affected_now"][30:34, 30:34].mean()), 5),
            "passed": bool(res_d34["p_affected_now"][30:34, 30:34].mean() > res_d30["p_affected_now"][30:34, 30:34].mean() + 0.25),
        },
        "4_contradictory_sensor_sources": {
            "mean_sensor_disagreement": round(conf_patch_dis, 4),
            "mean_obs_reliability": round(conf_patch_rel, 4),
            "mean_obs_uncertainty": round(conf_patch_unc, 4),
            "passed": bool(conf_patch_dis > 0.45 and conf_patch_rel < 0.35 and conf_patch_unc > 0.65),
        },
        "5_sudden_wind_shift_rotation": {
            "east_wind_east_sector_new6": round(east_sector_when_east_wind, 4),
            "east_wind_west_sector_new6": round(west_sector_when_east_wind, 4),
            "west_wind_west_sector_new6": round(west_sector_when_west_wind, 4),
            "west_wind_east_sector_new6": round(east_sector_when_west_wind, 4),
            "passed": bool(east_sector_when_east_wind > west_sector_when_east_wind and west_sector_when_west_wind > east_sector_when_west_wind),
        },
        "6_moisture_sensitivity_low_vs_high": {
            "low_moisture_0_08_sum_new6": round(float(res_dry["p_new_affected_6"].sum()), 2),
            "high_moisture_0_75_sum_new6": round(float(res_wet["p_new_affected_6"].sum()), 2),
            "low_moisture_mean_trans_base": round(float(res_dry["features"]["hist_transition_base_prob"].mean()), 4),
            "high_moisture_mean_trans_base": round(float(res_wet["features"]["hist_transition_base_prob"].mean()), 4),
            "passed": bool(res_dry["p_new_affected_6"].sum() >= res_wet["p_new_affected_6"].sum() and res_dry["features"]["hist_transition_base_prob"].mean() > res_wet["features"]["hist_transition_base_prob"].mean()),
        },
        "7_non_burnable_rock_invariant": {
            "rock_cell_count": int((~terrain["burnable"]).sum()),
            "max_prob_across_all_4_targets_under_extreme_heat": round(rock_max, 8),
            "passed": bool(rock_max == 0.0),
        },
        "8_frontier_vs_burned_interior_and_horizon_semantics": {
            "burned_interior_mean_new3": round(float(hold54_w.loc[interior_m, "p_new_affected_3"].mean()), 4),
            "burned_interior_mean_new6": round(float(hold54_w.loc[interior_m, "p_new_affected_6"].mean()), 4),
            "active_frontier_mean_new3": round(float(hold54_w.loc[frontier_m, "p_new_affected_3"].mean()), 4),
            "active_frontier_mean_new6": round(float(hold54_w.loc[frontier_m, "p_new_affected_6"].mean()), 4),
            "horizon_monotonicity_violations_new6_lt_new3": horizon_mono_violations,
            "passed": bool(
                hold54_w.loc[frontier_m, "p_new_affected_6"].mean() > hold54_w.loc[interior_m, "p_new_affected_6"].mean()
                and horizon_mono_violations == 0
            ),
        },
        "9_cutoff_progression_cal01": cutoff_prog,
    }


def run_complete_stage4_pipeline_and_reports(data_dir: Path = BLACKOUT_DIR) -> dict:
    """Runs full Stage 4 training, comparison, calibration, holdout, REDTEAM, and report generation."""
    t0 = time.perf_counter()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    engine, train_summary = train_all_stage4_models(data_dir=data_dir)
    state_est = HiddenStateEstimator.load()

    terrain, _ = load_and_clean_terrain(data_dir)
    tp_clean, _ = clean_thermal_packets(data_dir)
    wp_clean, _ = clean_weather_packets(data_dir)
    cal_truth = pd.read_csv(data_dir / "calibration_truth.csv")
    tp_cal = tp_clean[tp_clean["scenario_id"] == "CAL01"]
    wp_cal = wp_clean[wp_clean["scenario_id"] == "CAL01"]
    sensor_stats = calibrate_sensor_likelihood(tp_clean, cal_truth, fit_cutoffs=(18, 30, 42))

    # Build strict inference-mode features for CAL01 [18, 30, 42] & strictly held-out [54, 66]
    fit_feats = pd.concat(
        [
            build_stage4_checkpoint_features(tp_clean, wp_clean, terrain, state_est, engine.transition_bundle, "CAL01", cs)
            for cs in (18, 30, 42)
        ],
        ignore_index=True,
    )
    fit_m = fit_feats.merge(cal_truth.drop(columns=["burnable"]), on=["scenario_id", "cutoff_step", "cell_id"], how="inner")

    hold_feats = pd.concat(
        [
            build_stage4_checkpoint_features(tp_clean, wp_clean, terrain, state_est, engine.transition_bundle, "CAL01", cs)
            for cs in (54, 66)
        ],
        ignore_index=True,
    )
    hold_m = hold_feats.merge(cal_truth.drop(columns=["burnable"]), on=["scenario_id", "cutoff_step", "cell_id"], how="inner")

    # 1. Dataset & feature audit JSON
    audit_rep = _build_dataset_and_feature_audit(
        data_dir, cal_truth, fit_m, hold_m, train_summary["transition_model"]["data_audit"]
    )
    (REPORTS_DIR / "stage4_dataset_and_feature_audit.json").write_text(json.dumps(audit_rep, indent=2), encoding="utf-8")

    # 2. Fair holdout [54, 66] baseline & model comparisons across ALL 4 targets
    phys_fit = physics_only_baseline_predictions(terrain, wp_cal, tp_cal, sensor_stats, (18, 30, 42))
    phys_hold = physics_only_baseline_predictions(terrain, wp_cal, tp_cal, sensor_stats, (54, 66))
    pers_fit = simple_persistence_baselines(fit_feats)
    pers_hold = simple_persistence_baselines(hold_feats)

    # Winning coherent Stage 4 Engine predictions on holdout
    s4_hold_wide = engine.predict_wide(hold_feats)
    s4_54_mask = (hold_feats["cutoff_step"] == 54).to_numpy()
    s4_66_mask = (hold_feats["cutoff_step"] == 66).to_numpy()

    model_comp_holdout = {}
    holdout_detailed = {}
    cal_report_targets = {}
    cand_models = train_summary["candidate_models"]

    for tgt in TARGETS:
        y_fit = fit_m[tgt].to_numpy(dtype=int)
        y_hold = hold_m[tgt].to_numpy(dtype=int)
        thr_win = float(engine.bundles[tgt]["decision_threshold"])

        # Fit-only thresholds for baselines so comparison is strictly fair (zero holdout tuning!)
        thr_phys = select_threshold_from_oof(y_fit, phys_fit[tgt])
        thr_pers = select_threshold_from_oof(y_fit, pers_fit[tgt])

        lr_info = cand_models[tgt]["logistic_regression"]
        rf_info = cand_models[tgt]["random_forest"]
        burnable_h = hold_feats["burnable"].to_numpy(dtype=bool)
        p_lr_h = np.where(burnable_h, lr_info["estimator"].predict_proba(hold_feats[STAGE4_FEATURE_COLS])[:, 1], 0.0)
        p_rf_h = np.where(burnable_h, rf_info["estimator"].predict_proba(hold_feats[STAGE4_FEATURE_COLS])[:, 1], 0.0)
        p_win_h = s4_hold_wide[f"p_{tgt}"].to_numpy()

        m_pers = score_target_metrics(y_hold, pers_hold[tgt], thr_pers)
        m_phys = score_target_metrics(y_hold, phys_hold[tgt], thr_phys)
        m_lr = score_target_metrics(y_hold, p_lr_h, float(lr_info["threshold"]))
        m_rf = score_target_metrics(y_hold, p_rf_h, float(rf_info["threshold"]))
        m_win = score_target_metrics(y_hold, p_win_h, thr_win)
        m_win_050 = score_target_metrics(y_hold, p_win_h, 0.50)

        model_comp_holdout[tgt] = {
            "simple_persistence_baseline": m_pers,
            "physics_only_baseline": m_phys,
            f"logistic_regression_{lr_info['calibration_method']}": m_lr,
            f"random_forest_{rf_info['calibration_method']}": m_rf,
            "selected_stage4_coherent_engine": {
                "model_id": engine.bundles[tgt]["model_id"],
                "metrics_at_fit_threshold": m_win,
                "f1_at_default_0_50": m_win_050["f1"],
            },
            "per_checkpoint_holdout_selected": {
                "54": score_target_metrics(y_hold[s4_54_mask], p_win_h[s4_54_mask], thr_win),
                "66": score_target_metrics(y_hold[s4_66_mask], p_win_h[s4_66_mask], thr_win),
            },
        }

        holdout_detailed[tgt] = {
            "model_id": engine.bundles[tgt]["model_id"],
            "fit_cv_threshold": thr_win,
            "stratified_slices": _evaluate_all_slices(y_hold, p_win_h, thr_win, hold_m, tgt),
            "uncertainty_separation_check": {
                "observed_mean_obs_reliability": round(float(hold_m.loc[hold_m["coverage_flag"] == 1, "observation_reliability"].mean()), 4),
                "unobserved_mean_obs_reliability": round(float(hold_m.loc[hold_m["coverage_flag"] == 0, "observation_reliability"].mean()), 4),
                "note": "observation_reliability/uncertainty are Stage 3 telemetry heuristics preserved distinctly from predictive entropy.",
            },
            "rf_top_features_from_fit": engine.bundles[tgt]["rf_top_features"],
        }

        cal_report_targets[tgt] = {
            "fit_oof_18_30_42_comparison": train_summary["calibration_comparison"][tgt],
            "selected_calibration": engine.bundles[tgt]["calibration_params"],
            "holdout_54_66_reliability_diagrams": {
                f"logistic_regression_{lr_info['calibration_method']}": {"ece": m_lr["ece"], "brier": m_lr["brier"], "log_loss": m_lr["log_loss"], "bins": m_lr["reliability_bins"]},
                f"random_forest_{rf_info['calibration_method']}": {"ece": m_rf["ece"], "brier": m_rf["brier"], "log_loss": m_rf["log_loss"], "bins": m_rf["reliability_bins"]},
                "selected_stage4_coherent_engine": {"ece": m_win["ece"], "brier": m_win["brier"], "log_loss": m_win["log_loss"], "bins": m_win["reliability_bins"]},
            },
        }

    comp_rep = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ranking_vs_calibration_explanation": (
            "Ranking metrics (ROC-AUC, PR-AUC) evaluate monotonic risk ordering regardless of threshold or "
            "probability scale, whereas calibrated probability quality (Brier, LogLoss, ECE, Reliability Diagrams) "
            "measures whether predicted probabilities match empirical frequencies. Low-prevalence targets "
            "(burning_now ~9.8%, new_affected_3 ~5.7% in holdout) naturally yield calibrated probabilities below 0.50, "
            "so blind thr=0.50 collapses recall/F1 despite strong ranking; thresholds must be chosen on fit-CV OOF."
        ),
        "model_b_historical_transitions_group_cv": train_summary["transition_model"],
        "model_a_fit_oof_18_30_42": train_summary["oof_fit_comparison"],
        "model_a_holdout_54_66_fair_comparison": model_comp_holdout,
    }
    (REPORTS_DIR / "stage4_model_comparison.json").write_text(json.dumps(comp_rep, indent=2), encoding="utf-8")

    cal_rep = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "calibration_policy": "Calibrated strictly using nested LeaveOneGroupOut OOF inside CAL01 [18, 30, 42] (or GroupKFold(5) for Model B). CAL01 [54, 66] never accessed for calibration.",
        "known_limitation": "CAL01 has only 3 fit checkpoints [18, 30, 42], so isotonic regression over 3 checkpoints can step-overfit threshold plateaus compared with parametric sigmoid (Platt) calibration.",
        "model_b_transition_calibration": {
            k: {cal_m: {"log_loss": v["log_loss"], "brier": v["brier"], "ece": v["ece"], "bins": v["reliability_bins"]} for cal_m, v in cv.items()}
            for k, cv in train_summary["transition_model"]["comparison"].items()
        },
        "model_a_target_calibration": cal_report_targets,
    }
    (REPORTS_DIR / "stage4_calibration_report.json").write_text(json.dumps(cal_rep, indent=2), encoding="utf-8")

    # Blind unsupervised inference summary (never claims blind accuracy!)
    blind_forecasts = {}
    for sid in ("BLIND01", "BLIND02"):
        blind_forecasts[sid] = {}
        for cs in (18, 30, 42, 54, 66):
            res_b = engine.predict_checkpoint(sid, cs, tp_clean, wp_clean, terrain, state_est)
            blind_forecasts[sid][str(cs)] = {
                "truth_status": "BLIND_GROUND_TRUTH_UNAVAILABLE_NO_ACCURACY_CLAIMED",
                "expected_burning_cells": round(float(res_b["p_burning_now"].sum()), 1),
                "expected_affected_cells": round(float(res_b["p_affected_now"].sum()), 1),
                "expected_new_affected_3_cells": round(float(res_b["p_new_affected_3"].sum()), 1),
                "expected_new_affected_6_cells": round(float(res_b["p_new_affected_6"].sum()), 1),
                "mean_obs_reliability": round(float(res_b["observation_reliability"].mean()), 4),
            }

    hold_rep = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout_cutoffs": [54, 66],
        "zero_holdout_leakage_note": "No parameters, thresholds, calibrators, or feature weights used [54, 66].",
        "targets": holdout_detailed,
        "blind_forecasts_unsupervised_only": blind_forecasts,
    }
    (REPORTS_DIR / "stage4_holdout_validation.json").write_text(json.dumps(hold_rep, indent=2), encoding="utf-8")

    # 5. Red-Team report
    redteam_rep = run_stage4_redteam_suite(engine, state_est, terrain, tp_clean, wp_clean, cal_truth, hold_feats)
    redteam_rep["runtime_seconds"] = round(float(time.perf_counter() - t0), 2)
    redteam_rep["artifact_sizes_bytes"] = {
        p.name: int(p.stat().st_size)
        for p in sorted(PREDICTIVE_MODEL_DIR.glob("*.joblib"))
    }
    redteam_rep["software_versions"] = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    (REPORTS_DIR / "stage4_redteam_report.json").write_text(json.dumps(redteam_rep, indent=2), encoding="utf-8")

    # 6. Markdown summary
    md = [
        "# FIRELINE — Stage 4: Predictive AI Engine Summary",
        "",
        f"Generated: `{hold_rep['generated_at_utc']}` | Runtime: `{redteam_rep['runtime_seconds']}s` | "
        f"Python `{platform.python_version()}`, scikit-learn `{sklearn.__version__}`, NumPy `{np.__version__}`",
        "",
        "## Model B — One-Step Spread Transition (`historical_transitions.csv`, 12,000 dedup / 120 scenarios GroupKFold-5)",
        "| Candidate | ROC-AUC | PR-AUC | Brier | LogLoss | ECE | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    mb_c = train_summary["transition_model"]["comparison"]
    for label, row in [
        ("Simple Heuristic Baseline", mb_c["simple_heuristic_baseline"]["uncalibrated"]),
        ("Logistic Regression (uncalibrated)", mb_c["logistic_regression"]["uncalibrated"]),
        ("Random Forest (isotonic)", mb_c["random_forest"]["isotonic"]),
    ]:
        md.append(f"| {label} | {row['roc_auc']} | {row['pr_auc']} | {row['brier']} | {row['log_loss']} | {row['ece']} | {row['f1']} |")

    md.extend([
        "",
        "## Model A — CAL01 Strict Holdout `[54, 66]` Fair Comparison (`n = 8,192`)",
        "| Target | Model / Baseline | Thr | ROC-AUC | PR-AUC | Brier | LogLoss | ECE | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tgt in TARGETS:
        hc = model_comp_holdout[tgt]
        lr_k = [k for k in hc if k.startswith("logistic_regression_")][0]
        rf_k = [k for k in hc if k.startswith("random_forest_")][0]
        rows = [
            ("Persistence Baseline", hc["simple_persistence_baseline"]),
            ("Physics-Only Baseline", hc["physics_only_baseline"]),
            (f"LR ({lr_k.split('_')[-1]})", hc[lr_k]),
            (f"RF ({rf_k.split('_')[-1]})", hc[rf_k]),
            ("Selected Stage 4 Engine", hc["selected_stage4_coherent_engine"]["metrics_at_fit_threshold"]),
        ]
        for lbl, r in rows:
            md.append(f"| `{tgt}` | {lbl} | {r['threshold']} | {r['roc_auc']} | {r['pr_auc']} | {r['brier']} | {r['log_loss']} | {r['ece']} | {r['f1']} |")

    md.extend([
        "",
        "## Red-Team Verification Gates",
        f"- Causal Future-Packet Invariance (`CAL01 t=18,30`, `BLIND01 t=30,54`): **{all(v['all_4_targets_bit_identical'] for v in redteam_rep['1_causal_future_packet_corruption_invariance'].values())}**",
        f"- Missing Observation Region (`12x12` border affected={redteam_rep['2_missing_observation_regions']['blackout_12x12_border_missing_mean_p_affected']}, far burn={redteam_rep['2_missing_observation_regions']['far_isolated_unobserved_mean_p_burning']}): **{redteam_rep['2_missing_observation_regions']['passed']}**",
        f"- Delayed Packet Gate (`av=34`): **{redteam_rep['3_delayed_sensor_packets']['passed']}**",
        f"- Contradictory Sensors (`DRONE_A=0.92 vs DRONE_B=0.10`): **{redteam_rep['4_contradictory_sensor_sources']['passed']}**",
        f"- Sudden Wind Shift Rotation (`270 vs 90 deg`): **{redteam_rep['5_sudden_wind_shift_rotation']['passed']}**",
        f"- Moisture Sensitivity (`0.08 vs 0.75`): **{redteam_rep['6_moisture_sensitivity_low_vs_high']['passed']}**",
        f"- Non-Burnable Rock = 0 (`max={redteam_rep['7_non_burnable_rock_invariant']['max_prob_across_all_4_targets_under_extreme_heat']}`): **{redteam_rep['7_non_burnable_rock_invariant']['passed']}**",
        f"- Frontier > Burned Interior & `new6 >= new3`: **{redteam_rep['8_frontier_vs_burned_interior_and_horizon_semantics']['passed']}**",
        "",
        "## Reproduce",
        "```powershell",
        "python fireline_system/predictive/evaluate.py",
        "python fireline_system/tests/test_stage4_predictive_engine.py",
        "```",
    ])
    (REPORTS_DIR / "stage4_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Record verified Stage 4 execution + artifact hashes in SQLite database
    from core.db import FirelineDB
    db = FirelineDB()
    artifact_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(PREDICTIVE_MODEL_DIR.glob("*.joblib"))
    }
    compact_holdout = {
        t: model_comp_holdout[t]["selected_stage4_coherent_engine"]["metrics_at_fit_threshold"]
        for t in TARGETS
    }
    compact_redteam = {
        k: (v["passed"] if isinstance(v, dict) and "passed" in v else v)
        for k, v in redteam_rep.items()
        if k in (
            "1_causal_future_packet_corruption_invariance",
            "2_missing_observation_regions",
            "3_delayed_sensor_packets",
            "4_contradictory_sensor_sources",
            "5_sudden_wind_shift_rotation",
            "6_moisture_sensitivity_low_vs_high",
            "7_non_burnable_rock_invariant",
            "8_frontier_vs_burned_interior_and_horizon_semantics",
        )
    }
    db.record_stage4_run(
        run_id="stage4_predictive_v1_cal01_holdout",
        model_ids={t: v["model_id"] for t, v in train_summary["selected_bundles"].items()},
        holdout_metrics=compact_holdout,
        redteam_gates=compact_redteam,
        artifact_hashes=artifact_hashes,
    )
    db.log_audit("run_stage4_pipeline", "predictive/evaluate.py", "ok", f"runtime={redteam_rep['runtime_seconds']}s")

    return {
        "train_summary": train_summary,
        "holdout_comparison": model_comp_holdout,
        "redteam": redteam_rep,
        "runtime_seconds": redteam_rep["runtime_seconds"],
    }


if __name__ == "__main__":
    out = run_complete_stage4_pipeline_and_reports()
    print(json.dumps({
        "runtime_seconds": out["runtime_seconds"],
        "selected_models": {t: v["model_id"] for t, v in out["train_summary"]["selected_bundles"].items()},
        "holdout_comparison_compact": {
            t: {
                k: ({sk: sv for sk, sv in v.items() if sk != "reliability_bins"} if isinstance(v, dict) and "roc_auc" in v else v)
                for k, v in mdict.items() if k in ("simple_persistence_baseline", "physics_only_baseline") or k.startswith("logistic_regression_") or k.startswith("random_forest_")
            }
            for t, mdict in out["holdout_comparison"].items()
        },
        "redteam_gates": {
            k: v["passed"] if isinstance(v, dict) and "passed" in v else v
            for k, v in out["redteam"].items()
            if k not in ("9_cutoff_progression_cal01", "artifact_sizes_bytes", "software_versions")
        },
        "artifact_sizes_bytes": out["redteam"]["artifact_sizes_bytes"],
    }, indent=2))
