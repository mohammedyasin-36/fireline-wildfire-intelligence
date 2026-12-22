"""Stage 4: Multi-Horizon Predictive AI Engine (0m Burning/Affected + 30m/60m Spread).

Trains and compares Logistic Regression vs Random Forest (uncalibrated, sigmoid, isotonic)
strictly on CAL01 fit checkpoints [18, 30, 42] using Leave-One-Checkpoint-Out grouped CV
(holding out [54, 66] completely from training, feature selection, threshold tuning, and
calibration). Enforces hard probability invariants (non-burnable rock = 0, affected >= burning,
new_affected_6 >= new_affected_3, new_affected_k disjoint from already-affected interior),
and saves one self-contained versioned artifact per target under models/predictive/:
  - model_burning_now.joblib
  - model_affected_now.joblib
  - model_new_affected_3.joblib
  - model_new_affected_6.joblib
"""

from __future__ import annotations

import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
from predictive.features import (
    STAGE4_FEATURE_COLS,
    build_stage4_checkpoint_features,
    compute_causal_loco_state_features,
)
from predictive.transition_model import (
    PREDICTIVE_MODEL_DIR,
    TRANSITION_MODEL_PATH,
    load_transition_bundle,
    train_and_compare_transition_models,
)

TARGETS = (
    "burning_now",
    "affected_now",
    "new_affected_3",
    "new_affected_6",
)

TARGET_HORIZONS = {
    "burning_now": {"steps": 0, "minutes": 0, "label": "0_steps_0min_current"},
    "affected_now": {"steps": 0, "minutes": 0, "label": "0_steps_0min_cumulative"},
    "new_affected_3": {"steps": 3, "minutes": 30, "label": "3_steps_30min_new_spread"},
    "new_affected_6": {"steps": 6, "minutes": 60, "label": "6_steps_60min_new_spread"},
}

ENGINE_VERSION = "stage4_predictive_v1.0.0"


def target_artifact_path(target: str, model_dir: Path = PREDICTIVE_MODEL_DIR) -> Path:
    if target not in TARGETS:
        raise ValueError(f"Unknown Stage 4 target: {target}")
    return model_dir / f"model_{target}.joblib"


class _OOFCalibratedWrapper:
    """Wraps a fitted base sklearn Pipeline with a 1D OOF calibrator (sigmoid Platt or isotonic).

    Keeps full-fold training for the base classifier while fitting calibration strictly out-of-fold
    inside fit checkpoints [18, 30, 42] so holdout [54, 66] is never accessed.
    """

    def __init__(self, base_estimator, method: str, calibrator=None):
        self.base_estimator = base_estimator
        self.method = method
        self.calibrator = calibrator

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)

    @classmethod
    def fit_calibrator(cls, p_oof: np.ndarray, y_true: np.ndarray, method: str):
        if method == "uncalibrated":
            return None
        if method == "sigmoid":
            # C=1e4 fits unregularized 2-parameter Platt scaling without shrinking positive slopes
            lr = LogisticRegression(C=1e4, max_iter=500, random_state=config.RANDOM_SEED)
            lr.fit(cls._logit(p_oof), y_true)
            return lr
        if method == "isotonic":
            iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
            iso.fit(np.clip(p_oof, 0.0, 1.0), y_true)
            return iso
        raise ValueError(f"Unsupported calibration method: {method}")

    def apply_calibrator(self, p_raw: np.ndarray) -> np.ndarray:
        if self.method == "uncalibrated" or self.calibrator is None:
            return np.clip(p_raw, 0.0, 1.0).astype(np.float32)
        if self.method == "sigmoid":
            return np.clip(self.calibrator.predict_proba(self._logit(p_raw))[:, 1], 0.0, 1.0).astype(np.float32)
        if self.method == "isotonic":
            return np.clip(self.calibrator.predict(np.clip(p_raw, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)
        raise ValueError(f"Unsupported calibration method: {self.method}")

    def predict_proba(self, X) -> np.ndarray:
        p1 = self.base_estimator.predict_proba(X)[:, 1]
        p1_cal = self.apply_calibrator(p1).astype(np.float64)
        return np.column_stack([1.0 - p1_cal, p1_cal])


def make_candidate_pipeline(model_kind: str, target: str) -> Pipeline:
    """Builds leak-free sklearn Pipeline with SimpleImputer & StandardScaler fit strictly per fold."""
    if model_kind == "logistic_regression":
        c_val = 0.08 if target != "affected_now" else 0.25
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=c_val, max_iter=1500, random_state=config.RANDOM_SEED)),
        ])
    if model_kind == "random_forest":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=220,
                max_depth=8 if target != "affected_now" else 9,
                min_samples_leaf=16,
                max_features="sqrt",
                random_state=config.RANDOM_SEED,
                n_jobs=-1,
            )),
        ])
    raise ValueError(f"Unknown model_kind: {model_kind}")


def calibration_bins_and_ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[list[dict], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = max(len(y_true), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        mp = float(p[m].mean())
        emp = float(y_true[m].mean())
        ece += (cnt / n) * abs(mp - emp)
        bins.append({
            "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
            "count": cnt,
            "mean_pred_prob": round(mp, 4),
            "observed_pos_rate": round(emp, 4),
            "abs_gap": round(abs(mp - emp), 4),
        })
    return bins, round(float(ece), 5)


def score_target_metrics(y_true: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_bin = np.asarray(y_true, dtype=int)
    y_hat = (p_clip >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_bin, y_hat, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_bin)) > 1
    bins, ece = calibration_bins_and_ece(y_bin, p_clip, n_bins=10)
    return {
        "threshold": round(float(threshold), 3),
        "n": int(len(y_bin)),
        "pos_count": int(y_bin.sum()),
        "pos_prevalence": round(float(y_bin.mean()), 5) if len(y_bin) else 0.0,
        "pred_pos_count": int(y_hat.sum()),
        "pred_pos_prevalence": round(float(y_hat.mean()), 5) if len(y_bin) else 0.0,
        "roc_auc": round(float(roc_auc_score(y_bin, p_clip)), 4) if has_both else None,
        "pr_auc": round(float(average_precision_score(y_bin, p_clip)), 4) if has_both else None,
        "brier": round(float(brier_score_loss(y_bin, p_clip)), 5) if len(y_bin) else None,
        "log_loss": round(float(log_loss(y_bin, p_clip, labels=[0, 1])), 5) if len(y_bin) else None,
        "ece": ece,
        "precision": round(float(precision_score(y_bin, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(y_bin, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(y_bin, y_hat, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "reliability_bins": bins,
    }


def select_threshold_from_oof(y_true: np.ndarray, p_oof: np.ndarray) -> float:
    """Selects classification threshold strictly on fit OOF probabilities (max F1)."""
    best_thr, best_f1 = 0.50, -1.0
    for th in np.linspace(0.05, 0.65, 25):
        f1 = float(f1_score(y_true, (p_oof >= th).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(th)
    return round(best_thr, 3)


def _nested_loco_oof_probs(
    fit_df: pd.DataFrame,
    target: str,
    model_kind: str,
    feature_cols: list[str],
) -> dict[str, np.ndarray]:
    """Computes strictly out-of-fold Leave-One-Checkpoint-Out probabilities inside [18, 30, 42]
    without ever touching [54, 66].

    Notes on N=3 checkpoint calibration:
      - Nested 2-level LeaveOneGroupOut leaves N=1 checkpoint per inner fold (which distorts slope
        across checkpoints for non-parametric isotonic regression and shifts logit scale). We record
        'nested_sigmoid' and 'nested_isotonic' transparently for calibration auditing, while 'sigmoid'
        fits a 2-parameter Platt (C=1e4) map directly on the 3-fold OOF raw predictions so the
        fit-CV threshold matches the exact probability scale of the persisted calibrated model.
    """
    X = fit_df[feature_cols]
    y = fit_df[target].to_numpy(dtype=int)
    groups = fit_df["cutoff_step"].to_numpy()
    burnable = fit_df["burnable"].to_numpy(dtype=bool)
    logo = LeaveOneGroupOut()

    oof = {
        "uncalibrated": np.zeros(len(fit_df), dtype=np.float32),
        "sigmoid": np.zeros(len(fit_df), dtype=np.float32),
        "isotonic": np.zeros(len(fit_df), dtype=np.float32),
        "nested_sigmoid": np.zeros(len(fit_df), dtype=np.float32),
    }

    for tr_idx, va_idx in logo.split(X, y, groups=groups):
        X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        X_va = X.iloc[va_idx]

        base = clone(make_candidate_pipeline(model_kind, target))
        base.fit(X_tr, y_tr)
        p_raw_va = np.clip(base.predict_proba(X_va)[:, 1], 0.0, 1.0).astype(np.float32)
        oof["uncalibrated"][va_idx] = np.where(burnable[va_idx], p_raw_va, 0.0)

        inner_oof = np.zeros(len(tr_idx), dtype=np.float32)
        for itr, iva in LeaveOneGroupOut().split(X_tr, y_tr, groups=g_tr):
            ib = clone(make_candidate_pipeline(model_kind, target))
            ib.fit(X_tr.iloc[itr], y_tr[itr])
            inner_oof[iva] = np.clip(ib.predict_proba(X_tr.iloc[iva])[:, 1], 0.0, 1.0)

        nsig_obj = _OOFCalibratedWrapper.fit_calibrator(inner_oof, y_tr, "sigmoid")
        oof["nested_sigmoid"][va_idx] = np.where(
            burnable[va_idx], _OOFCalibratedWrapper(base, "sigmoid", nsig_obj).apply_calibrator(p_raw_va), 0.0
        )
        niso_obj = _OOFCalibratedWrapper.fit_calibrator(inner_oof, y_tr, "isotonic")
        oof["isotonic"][va_idx] = np.where(
            burnable[va_idx], _OOFCalibratedWrapper(base, "isotonic", niso_obj).apply_calibrator(p_raw_va), 0.0
        )

    # 2-parameter Platt sigmoid fitted strictly on 3-fold OOF raw predictions [18, 30, 42]
    sig_obj = _OOFCalibratedWrapper.fit_calibrator(oof["uncalibrated"], y, "sigmoid")
    oof["sigmoid"] = np.where(
        burnable,
        _OOFCalibratedWrapper(None, "sigmoid", sig_obj).apply_calibrator(oof["uncalibrated"]),
        0.0,
    ).astype(np.float32)
    return oof


def fit_target_model(
    fit_df: pd.DataFrame,
    target: str,
    model_kind: str,
    cal_method: str,
    feature_cols: list[str],
    oof_raw: np.ndarray | None = None,
):
    """Fits the final target classifier strictly on fit checkpoints [18, 30, 42]."""
    X = fit_df[feature_cols]
    y = fit_df[target].to_numpy(dtype=int)
    base = clone(make_candidate_pipeline(model_kind, target)).fit(X, y)
    if cal_method == "uncalibrated":
        return base
    if oof_raw is None:
        oof_raw = _nested_loco_oof_probs(fit_df, target, model_kind, feature_cols)["uncalibrated"]
    cal_obj = _OOFCalibratedWrapper.fit_calibrator(oof_raw, y, cal_method)
    return _OOFCalibratedWrapper(base, cal_method, cal_obj)


def train_all_stage4_models(
    data_dir: Path = BLACKOUT_DIR,
    model_dir: Path = PREDICTIVE_MODEL_DIR,
    fit_cutoffs: tuple[int, ...] = (18, 30, 42),
    holdout_cutoffs: tuple[int, ...] = (54, 66),
) -> tuple["PredictiveEngine", dict]:
    """Trains Model B (transition_model.joblib) and all 4 Model A target artifacts strictly on fit_cutoffs.

    Model algorithm selection, calibration selection (uncalibrated vs sigmoid vs isotonic), and
    decision-threshold selection are performed STRICTLY via nested Leave-One-Checkpoint-Out CV over
    fit_cutoffs [18, 30, 42]. Holdout checkpoints [54, 66] are untouched until final evaluation.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    t_bundle, trans_summary = train_and_compare_transition_models(data_dir=data_dir, save_artifact=True)

    terrain, _ = load_and_clean_terrain(data_dir)
    tp_clean, _ = clean_thermal_packets(data_dir)
    wp_clean, _ = clean_weather_packets(data_dir)
    cal_truth = pd.read_csv(data_dir / "calibration_truth.csv")

    # Build strict Leave-One-Checkpoint-Out Stage 3 hidden state + Stage 4 causal features for fit_cutoffs
    fit_feats = compute_causal_loco_state_features(
        tp_clean=tp_clean,
        wp_clean=wp_clean,
        terrain=terrain,
        cal_truth=cal_truth,
        transition_bundle=t_bundle,
        fit_cutoffs=fit_cutoffs,
    )
    fit_df = fit_feats.merge(
        cal_truth.drop(columns=["burnable"]),
        on=["scenario_id", "cutoff_step", "cell_id"],
        how="inner",
    )

    fitted_bundles: dict[str, dict] = {}
    oof_comparison: dict[str, dict] = {}
    candidate_models: dict[str, dict] = {t: {} for t in TARGETS}
    calibration_comparison: dict[str, dict] = {}

    for tgt in TARGETS:
        y_fit = fit_df[tgt].to_numpy(dtype=int)
        oof_comparison[tgt] = {}
        calibration_comparison[tgt] = {}
        candidates = []

        for kind in ("logistic_regression", "random_forest"):
            oof_by_cal = _nested_loco_oof_probs(fit_df, tgt, kind, STAGE4_FEATURE_COLS)
            oof_comparison[tgt][kind] = {}
            calibration_comparison[tgt][kind] = {}

            for cal_name, p_oof in oof_by_cal.items():
                thr = select_threshold_from_oof(y_fit, p_oof)
                metrics_opt = score_target_metrics(y_fit, p_oof, thr)
                metrics_050 = score_target_metrics(y_fit, p_oof, 0.50)
                entry = {
                    "oof_metrics_at_fit_thr": metrics_opt,
                    "oof_f1_at_050": metrics_050["f1"],
                }
                oof_comparison[tgt][kind][cal_name] = entry
                calibration_comparison[tgt][kind][cal_name] = {
                    "log_loss": metrics_opt["log_loss"],
                    "brier": metrics_opt["brier"],
                    "ece": metrics_opt["ece"],
                    "roc_auc": metrics_opt["roc_auc"],
                    "pr_auc": metrics_opt["pr_auc"],
                    "fit_selected_threshold": thr,
                    "oof_f1": metrics_opt["f1"],
                }
                # Compare isotonic transparently in calibration_comparison, but select only from
                # methods supported by N=3 checkpoints (uncalibrated & 2-parameter OOF Platt sigmoid).
                if cal_name in ("uncalibrated", "sigmoid"):
                    candidates.append((kind, cal_name, metrics_opt["log_loss"], metrics_opt["brier"], thr, p_oof))

            best_cal_for_algo = min(
                ("uncalibrated", "sigmoid"),
                key=lambda cm: (calibration_comparison[tgt][kind][cm]["log_loss"], calibration_comparison[tgt][kind][cm]["brier"]),
            )
            thr_algo = calibration_comparison[tgt][kind][best_cal_for_algo]["fit_selected_threshold"]
            est_algo = fit_target_model(
                fit_df, tgt, kind, best_cal_for_algo, STAGE4_FEATURE_COLS,
                oof_raw=oof_by_cal["uncalibrated"],
            )
            candidate_models[tgt][kind] = {
                "estimator": est_algo,
                "calibration_method": best_cal_for_algo,
                "threshold": thr_algo,
                "oof_summary": calibration_comparison[tgt][kind][best_cal_for_algo],
            }

        win_kind, win_cal, win_ll, win_br, win_thr, _ = min(candidates, key=lambda item: (item[2], item[3]))
        win_est = candidate_models[tgt][win_kind]["estimator"]

        # Fit reference RF/LR feature importance cleanly on all fit checkpoints
        rf_imp = {}
        rf_base = fit_target_model(fit_df, tgt, "random_forest", "uncalibrated", STAGE4_FEATURE_COLS)
        if hasattr(rf_base, "named_steps"):
            imps = rf_base.named_steps["clf"].feature_importances_
            rf_imp = {
                c: round(float(v), 4)
                for c, v in sorted(zip(STAGE4_FEATURE_COLS, imps), key=lambda x: -x[1])[:12]
            }

        bundle = {
            "model_version": ENGINE_VERSION,
            "model_id": f"stage4_{tgt}@{ENGINE_VERSION}:{win_kind}_{win_cal}",
            "target_name": tgt,
            "target_horizon": TARGET_HORIZONS[tgt]["label"],
            "horizon_steps": TARGET_HORIZONS[tgt]["steps"],
            "horizon_minutes": TARGET_HORIZONS[tgt]["minutes"],
            "selected_algorithm": win_kind,
            "calibration_method": win_cal,
            "decision_threshold": float(win_thr),
            "feature_names": list(STAGE4_FEATURE_COLS),
            "training_cutoffs": list(fit_cutoffs),
            "holdout_cutoffs_excluded": list(holdout_cutoffs),
            "training_data_provenance": {
                "scenario_id": "CAL01",
                "fit_cutoffs": list(fit_cutoffs),
                "rows": int(len(fit_df)),
                "positive_count": int(y_fit.sum()),
                "positive_prevalence": round(float(y_fit.mean()), 5),
                "stage3_features_oof": "Leave-One-Checkpoint-Out over [18, 30, 42]",
                "transition_dependency": t_bundle["model_id"],
            },
            "validation_methodology": "LeaveOneGroupOut(group=cutoff_step) across CAL01 fit checkpoints [18, 30, 42]; threshold & calibration selected strictly inside fit OOF; [54, 66] completely excluded.",
            "calibration_params": {
                "method": win_cal,
                "cv_strategy": "LeaveOneGroupOut(cutoff_step) over [18, 30, 42]" if win_cal != "uncalibrated" else "none",
                "fit_oof_log_loss": win_ll,
                "fit_oof_brier": win_br,
                "fit_oof_ece": calibration_comparison[tgt][win_kind][win_cal]["ece"],
            },
            "software_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
            "rf_top_features": rf_imp,
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "estimator": win_est,
        }
        joblib.dump(bundle, target_artifact_path(tgt, model_dir))
        fitted_bundles[tgt] = bundle

    engine = PredictiveEngine(bundles=fitted_bundles, transition_bundle=t_bundle)
    train_summary = {
        "transition_model": trans_summary,
        "oof_fit_comparison": oof_comparison,
        "calibration_comparison": calibration_comparison,
        "candidate_models": candidate_models,
        "selected_bundles": {t: {k: v for k, v in b.items() if k != "estimator"} for t, b in fitted_bundles.items()},
    }
    return engine, train_summary


class PredictiveEngine:
    """Modular offline inference interface for all four Stage 4 wildfire prediction horizons."""

    def __init__(self, bundles: dict[str, dict], transition_bundle: dict | None = None):
        for tgt in TARGETS:
            if tgt not in bundles or "estimator" not in bundles[tgt]:
                raise RuntimeError(f"Missing trained bundle or estimator for target '{tgt}'")
        self.bundles = bundles
        self.transition_bundle = transition_bundle

    @classmethod
    def load(cls, model_dir: Path = PREDICTIVE_MODEL_DIR) -> "PredictiveEngine":
        """Loads all trained Stage 4 model artifacts explicitly (fails loudly if missing)."""
        bundles = {}
        for tgt in TARGETS:
            p = target_artifact_path(tgt, model_dir)
            if not p.exists():
                raise FileNotFoundError(f"Missing required Stage 4 model artifact: {p}")
            bundles[tgt] = joblib.load(p)
        t_path = model_dir / TRANSITION_MODEL_PATH.name
        t_bundle = load_transition_bundle(t_path) if t_path.exists() else None
        return cls(bundles=bundles, transition_bundle=t_bundle)

    def predict_wide(
        self,
        feat_df: pd.DataFrame,
        override_estimators: dict[str, tuple] | None = None,
    ) -> pd.DataFrame:
        """Predicts all 4 targets on a 4,096-row causal feature table using saved feature ordering.

        Enforces physical/probabilistic invariants:
          1. Non-burnable rock cells (burnable == 0) have 0.0 probability on all 4 horizons.
          2. affected_now >= burning_now.
          3. Future new_affected_k is bounded by unburned headroom (1 - p_affected_now) so
             cumulative affected probability is never confused with new spread hazard!
          4. new_affected_6 >= new_affected_3.
        """
        if len(feat_df) == 0:
            raise ValueError("Cannot predict on empty feature DataFrame.")

        burnable = feat_df["burnable"].to_numpy(dtype=bool)
        raw_probs: dict[str, np.ndarray] = {}
        model_ids: dict[str, str] = {}

        for tgt in TARGETS:
            bundle = self.bundles[tgt]
            feat_cols = bundle["feature_names"]
            missing_cols = [c for c in feat_cols if c not in feat_df.columns]
            if missing_cols:
                raise ValueError(f"Input feature DataFrame missing required columns for {tgt}: {missing_cols}")

            X_in = feat_df[feat_cols]
            if override_estimators and tgt in override_estimators:
                est_obj, mid = override_estimators[tgt]
            else:
                est_obj, mid = bundle["estimator"], bundle["model_id"]

            p = est_obj.predict_proba(X_in)[:, 1].astype(np.float32)
            p = np.where(burnable, np.clip(p, 0.0, 1.0), 0.0)
            raw_probs[tgt] = p
            model_ids[tgt] = mid

        # Probability coherence without mutating target semantics:
        p_burn = raw_probs["burning_now"]
        p_aff = np.where(burnable, np.maximum(raw_probs["affected_now"], p_burn), 0.0).astype(np.float32)
        unaff_headroom = np.clip(1.0 - p_aff, 0.0, 1.0)
        p_new3 = np.where(burnable, np.minimum(raw_probs["new_affected_3"], unaff_headroom), 0.0).astype(np.float32)
        p_new6 = np.where(burnable, np.clip(np.maximum(raw_probs["new_affected_6"], p_new3), 0.0, unaff_headroom), 0.0).astype(np.float32)

        obs_rel = np.clip(feat_df["observation_reliability"].to_numpy(dtype=np.float32), 0.0, 1.0)
        obs_unc = np.clip(feat_df["observation_uncertainty"].to_numpy(dtype=np.float32), 0.0, 1.0)
        state_unc = np.clip(feat_df["state_uncertainty"].to_numpy(dtype=np.float32), 0.0, 1.0)

        out = pd.DataFrame({
            "scenario_id": feat_df["scenario_id"].to_numpy(),
            "cutoff_step": feat_df["cutoff_step"].to_numpy(dtype=int),
            "cell_id": feat_df["cell_id"].to_numpy(),
            "burnable": burnable.astype(np.int8),
            "coverage_flag": feat_df["coverage_flag"].to_numpy(dtype=np.int8),
            "sensor_disagreement": feat_df["sensor_disagreement"].to_numpy(dtype=np.float32),
            "p_burning_now": np.round(p_burn, 6),
            "p_affected_now": np.round(p_aff, 6),
            "p_new_affected_3": np.round(p_new3, 6),
            "p_new_affected_6": np.round(p_new6, 6),
            "observation_reliability": np.round(obs_rel, 5),
            "observation_uncertainty": np.round(obs_unc, 5),
            "state_uncertainty": np.round(state_unc, 5),
            "pred_unc_burning_now": np.round(4.0 * p_burn * (1.0 - p_burn), 5),
            "pred_unc_affected_now": np.round(4.0 * p_aff * (1.0 - p_aff), 5),
            "pred_unc_new_affected_3": np.round(4.0 * p_new3 * (1.0 - p_new3), 5),
            "pred_unc_new_affected_6": np.round(4.0 * p_new6 * (1.0 - p_new6), 5),
        })
        out.attrs["model_ids"] = model_ids
        return out

    def predict_grids(self, feat_df: pd.DataFrame) -> dict:
        """Accepts a single 4,096-cell cutoff feature table and returns 4 (64, 64) probability grids."""
        if len(feat_df) != N_ROWS * N_COLS:
            raise ValueError(f"Expected 4,096 rows for 64x64 grid prediction, got {len(feat_df)}")
        wide = self.predict_wide(feat_df)
        model_ids = wide.attrs["model_ids"]
        return {
            "scenario_id": str(wide["scenario_id"].iloc[0]),
            "cutoff_step": int(wide["cutoff_step"].iloc[0]),
            "p_burning_now": wide["p_burning_now"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS),
            "p_affected_now": wide["p_affected_now"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS),
            "p_new_affected_3": wide["p_new_affected_3"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS),
            "p_new_affected_6": wide["p_new_affected_6"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS),
            "observation_reliability": wide["observation_reliability"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS),
            "observation_uncertainty": wide["observation_uncertainty"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS),
            "state_uncertainty": wide["state_uncertainty"].to_numpy(dtype=np.float32).reshape(N_ROWS, N_COLS),
            "model_ids": model_ids,
        }

    def predict_records(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """Returns strict per-cell per-horizon schema with all 7 required Stage 4 fields."""
        wide = self.predict_wide(feat_df)
        model_ids = wide.attrs["model_ids"]
        blocks = []
        for tgt in TARGETS:
            p_arr = wide[f"p_{tgt}"].to_numpy(dtype=np.float32)
            pred_unc = wide[f"pred_unc_{tgt}"].to_numpy(dtype=np.float32)
            obs_unc = wide["observation_uncertainty"].to_numpy(dtype=np.float32)
            # Clear separation: observation_uncertainty reflects Stage 3 telemetry quality;
            # predictive_uncertainty_proxy reflects heuristic Bernoulli entropy (not statistical CI).
            comb_unc = np.round(np.clip(0.55 * pred_unc + 0.45 * obs_unc, 0.0, 1.0), 5)
            blocks.append(pd.DataFrame({
                "scenario_id": wide["scenario_id"],
                "cell_id": wide["cell_id"],
                "prediction_cutoff": wide["cutoff_step"],
                "target_name": tgt,
                "target_horizon": TARGET_HORIZONS[tgt]["label"],
                "predicted_probability": p_arr,
                "model_id": model_ids[tgt],
                "observation_reliability": wide["observation_reliability"],
                "uncertainty_indicator": comb_unc,
                "observation_uncertainty": obs_unc,
                "predictive_entropy_proxy": pred_unc,
            }))
        return pd.concat(blocks, ignore_index=True)

    def predict_checkpoint(
        self,
        scenario_id: str,
        cutoff_step: int,
        tp_clean: pd.DataFrame,
        wp_clean: pd.DataFrame,
        terrain: dict,
        state_estimator: HiddenStateEstimator,
    ) -> dict:
        """Convenience end-to-end causal checkpoint inference returning grids + tidy records."""
        feat_df = build_stage4_checkpoint_features(
            tp_clean=tp_clean,
            wp_clean=wp_clean,
            terrain=terrain,
            state_estimator=state_estimator,
            transition_bundle=self.transition_bundle,
            scenario_id=scenario_id,
            cutoff_step=cutoff_step,
        )
        grids = self.predict_grids(feat_df)
        grids["features"] = feat_df
        grids["records"] = self.predict_records(feat_df)
        return grids

    def to_agent_advisory_grids(self, feat_df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Adapts Stage 4 ML forecasts into clean (64, 64) float32 layers usable by
        MultiAgentCoordinator, FireSimulator, resource allocation, and THE BLACKOUT UI
        without mixing ML outputs into physics rollout arrays.
        """
        g = self.predict_grids(feat_df)
        pb = g["p_burning_now"]
        pa = g["p_affected_now"]
        pred_unc = np.clip(4.0 * pb * (1.0 - pb), 0.0, 1.0).astype(np.float32)
        combined_unc = np.clip(0.55 * pred_unc + 0.45 * g["observation_uncertainty"], 0.0, 1.0).astype(np.float32)
        return {
            "burning_now": pb,
            "affected_now": pa,
            "risk_cone_30m": g["p_new_affected_3"],
            "risk_cone_60m": g["p_new_affected_6"],
            "observation_reliability": g["observation_reliability"],
            "observation_uncertainty": g["observation_uncertainty"],
            "uncertainty": combined_unc,
        }
