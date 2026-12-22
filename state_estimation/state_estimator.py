"""Stage 3C: Hidden Wildfire State Estimator (Active Burning, Cumulative Affected, Reliability).

Trains Random Forest classifiers strictly on CAL01 fit cutoffs [18, 30, 42], evaluates out-of-sample
on strictly held-out CAL01 checkpoints [54, 66], compares directly against a Simple Sensor-Threshold
Baseline, and produces full 4,096-cell state reconstructions for CAL01, BLIND01, and BLIND02.

Crucially preserves the Stage 3 REDTEAM invariant:
  Unobserved cells (missing_flag=1) inherit spatial neighborhood & radial context features so
  missing sensor coverage NEVER automatically forces a zero-fire prediction!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import BLACKOUT_DIR, clean_thermal_packets, load_and_clean_terrain
from state_estimation.reliability import calibrate_source_reliability, compute_cell_reliability
from state_estimation.sensor_fusion import build_checkpoint_fusion_features

STATE_MODEL_DIR = config.MODELS_DIR / "state_estimation"
STAGE3_REPORT_PATH = config.BASE_DIR / "reports" / "stage3_sensor_fusion_report.json"

STATE_FEATURE_COLS = [
    "thermal_spatial_filled",
    "recent_smooth_s2",
    "recent_smooth_s4",
    "hist_smooth_s2",
    "hist_smooth_s4",
    "hot_density_s2",
    "hot_density_s4",
    "burnout_contrast",
    "thermal_mean",
    "thermal_median",
    "thermal_max",
    "thermal_reliability_fused",
    "hist_peak_thermal",
    "hist_mean_thermal",
    "hist_spatial_filled",
    "hist_obs_count",
    "source_count",
    "quality_mean",
    "observation_age",
    "sensor_disagreement",
    "observation_reliability",
    "coverage_flag",
    "missing_flag",
    "nbr3_thermal_mean",
    "nbr5_thermal_mean",
    "nbr3_hist_peak",
    "nbr3_obs_frac",
    "fuel_density",
    "fuel_moisture",
    "slope_deg",
    "land_cover_code",
]


def _eval_binary(y_true: np.ndarray, p_pred: np.ndarray, thr: float = 0.5) -> dict:
    p_clip = np.clip(p_pred, 1e-5, 1.0 - 1e-5)
    y_hat = (p_pred >= thr).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p_clip)), 4) if len(np.unique(y_true)) > 1 else 1.0,
        "brier": round(float(brier_score_loss(y_true, p_clip)), 5),
        "log_loss": round(float(log_loss(y_true, p_clip, labels=[0, 1])), 5),
        "precision": round(float(precision_score(y_true, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 4),
    }


def simple_sensor_threshold_baseline(feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Naive sensor-threshold baseline:
      - burning_prob: latest raw thermal mean clipped to [0, 1] (0.0 when unobserved!)
      - affected_prob: cumulative historical peak clipped to [0, 1] (0.0 when unobserved!)
    """
    burnable = feat_df["burnable"].to_numpy(dtype=bool)
    p_burn = np.nan_to_num(feat_df["thermal_mean"].to_numpy(dtype=np.float32), nan=0.0)
    p_aff = np.nan_to_num(feat_df["hist_peak_thermal"].to_numpy(dtype=np.float32), nan=0.0)
    p_burn = np.where(burnable, np.clip(p_burn, 0.0, 1.0), 0.0)
    p_aff = np.where(burnable, np.clip(p_aff, 0.0, 1.0), 0.0)
    return p_burn.astype(np.float32), p_aff.astype(np.float32)


class HiddenStateEstimator:
    """Reconstructs est_burning_prob, est_affected_prob, and observation_reliability."""

    def __init__(self, source_weights: dict[str, dict] | None = None):
        self.source_weights = source_weights
        self.burning_model: Pipeline | None = None
        self.affected_model: Pipeline | None = None

    def fit(self, train_df: pd.DataFrame) -> "HiddenStateEstimator":
        X = train_df[STATE_FEATURE_COLS]
        y_burn = train_df["burning_now"].to_numpy(dtype=int)
        y_aff = train_df["affected_now"].to_numpy(dtype=int)

        self.burning_model = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(
                n_estimators=180, max_depth=8, min_samples_leaf=14,
                random_state=42, n_jobs=-1,
            )),
        ])
        self.affected_model = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(
                n_estimators=180, max_depth=9, min_samples_leaf=12,
                random_state=42, n_jobs=-1,
            )),
        ])
        self.burning_model.fit(X, y_burn)
        self.affected_model.fit(X, y_aff)
        return self

    def predict(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        if self.burning_model is None or self.affected_model is None:
            raise RuntimeError("HiddenStateEstimator must be fitted or loaded before calling predict().")

        X = feat_df[STATE_FEATURE_COLS]
        burnable = feat_df["burnable"].to_numpy(dtype=bool)
        p_burn = self.burning_model.predict_proba(X)[:, 1].astype(np.float32)
        p_aff = self.affected_model.predict_proba(X)[:, 1].astype(np.float32)

        # Enforce rock non-burnable invariant & consistency (affected >= burning)
        p_burn = np.where(burnable, np.clip(p_burn, 0.0, 1.0), 0.0)
        p_aff = np.where(burnable, np.maximum(np.clip(p_aff, 0.0, 1.0), p_burn), 0.0)

        # Combined reconstruction uncertainty blends model entropy + observation uncertainty
        obs_unc = feat_df["observation_uncertainty"].to_numpy(dtype=np.float32)
        entropy_b = 4.0 * p_burn * (1.0 - p_burn)
        state_unc = np.clip(0.55 * entropy_b + 0.45 * obs_unc, 0.0, 1.0).astype(np.float32)

        return pd.DataFrame({
            "scenario_id": feat_df["scenario_id"],
            "cutoff_step": feat_df["cutoff_step"],
            "cell_id": feat_df["cell_id"],
            "est_burning_prob": np.round(p_burn, 5),
            "est_affected_prob": np.round(p_aff, 5),
            "observation_reliability": np.round(feat_df["observation_reliability"].to_numpy(dtype=np.float32), 5),
            "state_uncertainty": np.round(state_unc, 5),
            "coverage_flag": feat_df["coverage_flag"],
            "sensor_disagreement": np.round(feat_df["sensor_disagreement"].to_numpy(dtype=np.float32), 5),
        })

    def save(self, out_dir: Path = STATE_MODEL_DIR) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"source_weights": self.source_weights, "burning": self.burning_model, "affected": self.affected_model},
            out_dir / "stage3_state_estimator.joblib",
        )

    @classmethod
    def load(cls, out_dir: Path = STATE_MODEL_DIR) -> "HiddenStateEstimator":
        bundle = joblib.load(out_dir / "stage3_state_estimator.joblib")
        obj = cls(source_weights=bundle["source_weights"])
        obj.burning_model = bundle["burning"]
        obj.affected_model = bundle["affected"]
        return obj


def build_feature_table_for_checkpoints(
    tp_clean: pd.DataFrame,
    terrain: dict,
    source_weights: dict[str, dict],
    scenario_id: str,
    cutoffs: tuple[int, ...],
) -> pd.DataFrame:
    frames = []
    for cs in cutoffs:
        f_df = build_checkpoint_fusion_features(tp_clean, scenario_id=scenario_id, cutoff_step=cs, terrain=terrain)
        f_df = compute_cell_reliability(f_df, source_weights=source_weights)
        frames.append(f_df)
    return pd.concat(frames, ignore_index=True)


def run_stage3_pipeline(data_dir: Path = BLACKOUT_DIR) -> dict:
    """Runs complete Stage 3 pipeline:
      - Calibrates source reliability strictly on CAL01 [18, 30, 42]
      - Trains Random Forest HiddenStateEstimator strictly on CAL01 [18, 30, 42]
      - Evaluates strictly out-of-sample on CAL01 [54, 66] vs Simple Sensor-Threshold Baseline
      - Reconstructs BLIND01 and BLIND02 checkpoint states (no blind truth used!)
      - Saves joblib artifacts + reports/stage3_sensor_fusion_report.json
    """
    fit_cutoffs = (18, 30, 42)
    holdout_cutoffs = (54, 66)

    terrain, _ = load_and_clean_terrain(data_dir)
    tp_clean, _ = clean_thermal_packets(data_dir)
    cal_truth = pd.read_csv(data_dir / "calibration_truth.csv")

    source_weights = calibrate_source_reliability(tp_clean, cal_truth, fit_cutoffs=fit_cutoffs)

    fit_feats = build_feature_table_for_checkpoints(tp_clean, terrain, source_weights, "CAL01", fit_cutoffs)
    hold_feats = build_feature_table_for_checkpoints(tp_clean, terrain, source_weights, "CAL01", holdout_cutoffs)

    fit_merged = fit_feats.merge(cal_truth, on=["scenario_id", "cutoff_step", "cell_id"], how="inner")
    hold_merged = hold_feats.merge(cal_truth, on=["scenario_id", "cutoff_step", "cell_id"], how="inner")

    estimator = HiddenStateEstimator(source_weights=source_weights).fit(fit_merged)
    estimator.save()

    rf_pred_hold = estimator.predict(hold_feats)
    thr_burn_hold, thr_aff_hold = simple_sensor_threshold_baseline(hold_feats)

    y_burn_hold = hold_merged["burning_now"].to_numpy(dtype=int)
    y_aff_hold = hold_merged["affected_now"].to_numpy(dtype=int)

    # Also quantify performance specifically on UNOBSERVED (missing_flag == 1) holdout cells (REDTEAM test!)
    miss_mask = hold_feats["missing_flag"].to_numpy(dtype=int) == 1
    rf_miss_burn = _eval_binary(y_burn_hold[miss_mask], rf_pred_hold["est_burning_prob"].to_numpy()[miss_mask])
    thr_miss_burn = _eval_binary(y_burn_hold[miss_mask], thr_burn_hold[miss_mask])
    rf_miss_aff = _eval_binary(y_aff_hold[miss_mask], rf_pred_hold["est_affected_prob"].to_numpy()[miss_mask])
    thr_miss_aff = _eval_binary(y_aff_hold[miss_mask], thr_aff_hold[miss_mask])

    # Run blind inference summary across checkpoints (18, 30, 42, 54, 66)
    blind_summaries = {}
    for sid in ("BLIND01", "BLIND02"):
        bf = build_feature_table_for_checkpoints(tp_clean, terrain, source_weights, sid, (18, 30, 42, 54, 66))
        bp = estimator.predict(bf)
        blind_summaries[sid] = {
            str(cs): {
                "expected_burning_cells": round(float(g["est_burning_prob"].sum()), 1),
                "expected_affected_cells": round(float(g["est_affected_prob"].sum()), 1),
                "mean_observation_reliability": round(float(g["observation_reliability"].mean()), 4),
                "recent_coverage_pct": round(100.0 * float(g["coverage_flag"].mean()), 2),
                "conflict_cells": int((g["sensor_disagreement"] > 0.2).sum()),
            }
            for cs, g in bp.groupby("cutoff_step")
        }

    # Feature importances from burning & affected Random Forests
    fi_burn = {
        c: round(float(v), 4)
        for c, v in sorted(zip(STATE_FEATURE_COLS, estimator.burning_model.named_steps["rf"].feature_importances_), key=lambda x: -x[1])[:8]
    }
    fi_aff = {
        c: round(float(v), 4)
        for c, v in sorted(zip(STATE_FEATURE_COLS, estimator.affected_model.named_steps["rf"].feature_importances_), key=lambda x: -x[1])[:8]
    }

    report = {
        "fit_cutoffs": list(fit_cutoffs),
        "holdout_cutoffs": list(holdout_cutoffs),
        "source_reliability_cal01_fit": source_weights,
        "cal01_holdout_54_66_comparison": {
            "burning_now": {
                "sensor_threshold_baseline": _eval_binary(y_burn_hold, thr_burn_hold),
                "random_forest_fused": _eval_binary(y_burn_hold, rf_pred_hold["est_burning_prob"].to_numpy()),
            },
            "affected_now": {
                "sensor_threshold_baseline": _eval_binary(y_aff_hold, thr_aff_hold),
                "random_forest_fused": _eval_binary(y_aff_hold, rf_pred_hold["est_affected_prob"].to_numpy()),
            },
            "missing_coverage_cells_only_redteam": {
                "unobserved_cell_count": int(miss_mask.sum()),
                "burning_now_threshold": thr_miss_burn,
                "burning_now_rf": rf_miss_burn,
                "affected_now_threshold": thr_miss_aff,
                "affected_now_rf": rf_miss_aff,
            },
        },
        "top_features_burning": fi_burn,
        "top_features_affected": fi_aff,
        "blind_state_reconstructions": blind_summaries,
        "model_artifact": str(STATE_MODEL_DIR / "stage3_state_estimator.joblib"),
    }

    STAGE3_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    STAGE3_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_stage3_pipeline()
    print(json.dumps({
        "source_reliability": rep["source_reliability_cal01_fit"],
        "holdout_comparison": rep["cal01_holdout_54_66_comparison"],
        "top_features_burning": rep["top_features_burning"],
        "blind_state_reconstructions": rep["blind_state_reconstructions"],
    }, indent=2))
