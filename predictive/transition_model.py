"""Stage 4 Model B: One-Step Wildfire Spread Transition Model.

Uses core_reference/historical_transitions.csv (12,120 raw -> 12,000 deduplicated transitions
across 120 distinct scenarios). Strictly excludes scenario_id from predictive features, keeps
median imputation & standard scaling strictly inside each GroupKFold training fold, compares
Logistic Regression vs Random Forest vs Simple Fuel-Moisture Heuristic Baseline, evaluates
calibration (uncalibrated vs sigmoid vs isotonic on OOF), and saves:
  models/predictive/transition_model.joblib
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import BLACKOUT_DIR

PREDICTIVE_MODEL_DIR = config.MODELS_DIR / "predictive"
TRANSITION_MODEL_PATH = PREDICTIVE_MODEL_DIR / "transition_model.joblib"

TRANSITION_FEATURES = [
    "fuel_density",
    "moisture",
    "moisture_missing",
    "slope_deg",
    "wind_toward_target_ms",
    "distance_m",
]


def _calibration_bins_and_ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[list[dict], float]:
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


def _classification_metrics(y_true: np.ndarray, p: np.ndarray, thr: float) -> dict:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    y_hat = (p_clip >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    bins, ece = _calibration_bins_and_ece(y_true, p_clip, n_bins=10)
    return {
        "threshold": round(float(thr), 3),
        "n": int(len(y_true)),
        "pos_count": int(y_true.sum()),
        "pos_prevalence": round(float(y_true.mean()), 5),
        "pred_pos_count": int(y_hat.sum()),
        "pred_pos_prevalence": round(float(y_hat.mean()), 5),
        "roc_auc": round(float(roc_auc_score(y_true, p_clip)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p_clip)), 4),
        "brier": round(float(brier_score_loss(y_true, p_clip)), 5),
        "log_loss": round(float(log_loss(y_true, p_clip, labels=[0, 1])), 5),
        "ece": ece,
        "precision": round(float(precision_score(y_true, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "reliability_bins": bins,
    }


def _select_oof_threshold(y_true: np.ndarray, p_oof: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for th in np.linspace(0.10, 0.70, 25):
        f1 = float(f1_score(y_true, (p_oof >= th).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(th)
    return round(best_thr, 3)


def prepare_historical_transitions_raw_only(data_dir: Path = BLACKOUT_DIR) -> tuple[pd.DataFrame, dict]:
    """Deduplicates historical_transitions.csv and preserves raw missing values + moisture_missing flag.

    CRITICAL: Does NOT impute moisture globally so imputation fits strictly inside each CV fold!
    """
    ht_raw = pd.read_csv(data_dir / "core_reference" / "historical_transitions.csv")
    raw_rows = int(len(ht_raw))
    exact_dups = int(ht_raw.duplicated().sum())
    ht = ht_raw.drop_duplicates().reset_index(drop=True)
    ht["moisture_missing"] = ht["moisture"].isna().astype(np.float32)

    audit = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_dups,
        "dedup_rows": int(len(ht)),
        "distinct_scenarios": int(ht["scenario_id"].nunique()),
        "moisture_missing_count": int(ht["moisture_missing"].sum()),
        "positive_count": int(ht["ignited_next_step"].sum()),
        "positive_prevalence": round(float(ht["ignited_next_step"].mean()), 5),
        "scenario_id_excluded_from_features": True,
    }
    return ht, audit


def _make_transition_pipeline(model_kind: str) -> Pipeline:
    if model_kind == "logistic_regression":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=config.RANDOM_SEED)),
        ])
    if model_kind == "random_forest":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=16,
                random_state=config.RANDOM_SEED, n_jobs=-1,
            )),
        ])
    raise ValueError(f"Unknown transition model_kind: {model_kind}")


def _simple_heuristic_transition_baseline(X_df: pd.DataFrame) -> np.ndarray:
    """Transparent physics-free threshold/linear susceptibility proxy using fuel, moisture & wind."""
    fuel = np.nan_to_num(X_df["fuel_density"].to_numpy(dtype=np.float32), nan=0.5)
    moist = np.nan_to_num(X_df["moisture"].to_numpy(dtype=np.float32), nan=0.35)
    wind = np.nan_to_num(X_df["wind_toward_target_ms"].to_numpy(dtype=np.float32), nan=0.0)
    dist = np.nan_to_num(X_df["distance_m"].to_numpy(dtype=np.float32), nan=100.0)
    score = 0.35 * fuel * (1.0 - moist) + 0.025 * wind - 0.0015 * (dist - 100.0)
    return np.clip(score, 0.01, 0.99).astype(np.float32)


def train_and_compare_transition_models(
    data_dir: Path = BLACKOUT_DIR,
    save_artifact: bool = True,
) -> tuple[dict, dict]:
    """Runs GroupKFold(n_splits=5, group=scenario_id) over deduplicated historical_transitions.

    Inside every fold: SimpleImputer(median) + StandardScaler (for LR) fit strictly on X_train.
    Compares:
      - simple_heuristic_baseline
      - logistic_regression (uncalibrated, sigmoid, isotonic via inner GroupKFold)
      - random_forest (uncalibrated, sigmoid, isotonic via inner GroupKFold)
    Selects lowest GroupKFold OOF LogLoss candidate and persists transition_model.joblib.
    """
    ht, data_audit = prepare_historical_transitions_raw_only(data_dir)
    n_groups = int(ht["scenario_id"].nunique())
    n_splits = 5 if n_groups >= 5 else n_groups
    gkf = GroupKFold(n_splits=n_splits)

    X = ht[TRANSITION_FEATURES].copy()
    y = ht["ignited_next_step"].to_numpy(dtype=int)
    groups = ht["scenario_id"].to_numpy()

    # Heuristic baseline OOF (no fitting)
    p_heur = _simple_heuristic_transition_baseline(X)
    thr_heur = _select_oof_threshold(y, p_heur)
    comp = {
        "simple_heuristic_baseline": {
            "uncalibrated": _classification_metrics(y, p_heur, thr_heur),
        }
    }

    oof_store: dict[tuple[str, str], np.ndarray] = {}
    for kind in ("logistic_regression", "random_forest"):
        comp[kind] = {}
        oof_raw = np.zeros(len(ht), dtype=np.float32)
        oof_sig = np.zeros(len(ht), dtype=np.float32)
        oof_iso = np.zeros(len(ht), dtype=np.float32)

        for tr_idx, va_idx in gkf.split(X, y, groups=groups):
            X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
            X_va = X.iloc[va_idx]

            base = _make_transition_pipeline(kind).fit(X_tr, y_tr)
            oof_raw[va_idx] = base.predict_proba(X_va)[:, 1]

            inner_cv = list(GroupKFold(n_splits=4).split(X_tr, y_tr, groups=g_tr))
            cal_sig = CalibratedClassifierCV(_make_transition_pipeline(kind), method="sigmoid", cv=inner_cv)
            cal_sig.fit(X_tr, y_tr)
            oof_sig[va_idx] = cal_sig.predict_proba(X_va)[:, 1]

            cal_iso = CalibratedClassifierCV(_make_transition_pipeline(kind), method="isotonic", cv=inner_cv)
            cal_iso.fit(X_tr, y_tr)
            oof_iso[va_idx] = cal_iso.predict_proba(X_va)[:, 1]

        for cal_name, p_arr in (("uncalibrated", oof_raw), ("sigmoid", oof_sig), ("isotonic", oof_iso)):
            oof_store[(kind, cal_name)] = p_arr
            # Fold-safe threshold check uses out-of-fold threshold per split so validation doesn't tune itself
            fold_preds = np.zeros(len(ht), dtype=int)
            for tr_idx, va_idx in gkf.split(X, y, groups=groups):
                f_thr = _select_oof_threshold(y[tr_idx], p_arr[tr_idx])
                fold_preds[va_idx] = (p_arr[va_idx] >= f_thr).astype(int)
            m = _classification_metrics(y, p_arr, _select_oof_threshold(y, p_arr))
            m["nested_fold_f1"] = round(float(f1_score(y, fold_preds, zero_division=0)), 4)
            comp[kind][cal_name] = m

    # Select best calibrated/uncalibrated model by GroupKFold OOF log_loss
    candidates = [
        (kind, cal_name, comp[kind][cal_name]["log_loss"], comp[kind][cal_name]["brier"], comp[kind][cal_name]["roc_auc"])
        for kind in ("logistic_regression", "random_forest")
        for cal_name in ("uncalibrated", "sigmoid", "isotonic")
    ]
    best_kind, best_cal, best_ll, _, _ = min(candidates, key=lambda t: (t[2], t[3]))

    # Fit final winning estimator on all 12,000 deduplicated rows using GroupKFold calibration if calibrated
    full_cv = list(gkf.split(X, y, groups=groups))
    base_full = _make_transition_pipeline(best_kind).fit(X, y)
    if best_cal == "uncalibrated":
        final_estimator = base_full
    else:
        final_estimator = CalibratedClassifierCV(_make_transition_pipeline(best_kind), method=best_cal, cv=full_cv)
        final_estimator.fit(X, y)

    # Also fit transparent logistic regression pipeline for direct coefficient inspection
    lr_full = _make_transition_pipeline("logistic_regression").fit(X, y)
    rf_full = _make_transition_pipeline("random_forest").fit(X, y)
    lr_coefs = {
        feat: round(float(w), 4)
        for feat, w in zip(TRANSITION_FEATURES, lr_full.named_steps["clf"].coef_[0])
    }
    rf_imp = {
        feat: round(float(v), 4)
        for feat, v in sorted(zip(TRANSITION_FEATURES, rf_full.named_steps["clf"].feature_importances_), key=lambda x: -x[1])
    }

    best_thr = float(comp[best_kind][best_cal]["threshold"])
    bundle = {
        "model_version": "stage4_transition_v1.0.0",
        "model_id": f"stage4_transition:{best_kind}:{best_cal}",
        "target_name": "ignited_next_step",
        "target_horizon": "1_step_10min_pairwise_spread",
        "selected_algorithm": best_kind,
        "calibration_method": best_cal,
        "decision_threshold": best_thr,
        "feature_names": list(TRANSITION_FEATURES),
        "training_data_provenance": {
            "source": "core_reference/historical_transitions.csv",
            **data_audit,
        },
        "validation_methodology": f"GroupKFold(n_splits={n_splits}, group=scenario_id) over {n_groups} distinct scenarios; preprocessing (SimpleImputer+StandardScaler) inside each fold.",
        "calibration_params": {
            "method": best_cal,
            "cv_folds": n_splits if best_cal != "uncalibrated" else 0,
        },
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "estimator": final_estimator,
        "lr_reference": lr_full,
        "rf_reference": rf_full,
    }

    if save_artifact:
        PREDICTIVE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, TRANSITION_MODEL_PATH)

    summary = {
        "data_audit": data_audit,
        "validation_methodology": bundle["validation_methodology"],
        "selected_model_id": bundle["model_id"],
        "comparison": comp,
        "lr_standardized_coefficients": lr_coefs,
        "rf_feature_importances": rf_imp,
        "artifact_path": str(TRANSITION_MODEL_PATH),
    }
    return bundle, summary


def load_transition_bundle(path: Path = TRANSITION_MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage 4 transition model artifact: {path}")
    return joblib.load(path)


def predict_transition_probs(bundle: dict, X_df: pd.DataFrame) -> np.ndarray:
    cols = bundle["feature_names"]
    X_in = X_df[cols].copy()
    probs = bundle["estimator"].predict_proba(X_in)[:, 1]
    return np.clip(probs, 0.0, 1.0).astype(np.float32)
