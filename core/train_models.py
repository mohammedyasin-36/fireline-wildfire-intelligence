import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.schema_adapter import detect_leakage_columns, harmonize_columns, infer_target_column, load_any_tabular

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


def train_and_evaluate(dataset_path: Path | None = None, target_col: str | None = None) -> dict:
    """Schema-agnostic, auto-task-routing ML pipeline (supports unknown 12th-hour datasets)."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(dataset_path) if dataset_path else (config.DATA_PROCESSED_DIR / "train_table.csv")
    df_raw = load_any_tabular(path)
    df, rename_log = harmonize_columns(df_raw)
    df = df.drop_duplicates().reset_index(drop=True)

    target = target_col if (target_col and target_col in df.columns) else infer_target_column(df)
    leakage_cols = detect_leakage_columns(df, target)

    # Select numeric feature columns excluding target, timestamp, and leakage columns
    exclude = set(leakage_cols + [target, "timestamp", "lat", "lon"])
    feature_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    if not feature_cols:
        raise ValueError("No numeric features found for ML training.")

    X = df[feature_cols].copy()
    y = df[target].copy()

    # Drop rows with missing target
    valid_mask = y.notna()
    X, y = X.loc[valid_mask], y.loc[valid_mask]

    # Auto-detect classification vs regression
    is_classification = (y.nunique() <= 10) or (not pd.api.types.is_float_dtype(y) and y.nunique() <= 15)

    # Time-ordered split if timestamp exists, else stratified/random split
    if "timestamp" in df.columns:
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        split_method = "temporal_80_20"
    else:
        strat = y if (is_classification and y.value_counts().min() >= 2) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=config.RANDOM_SEED, stratify=strat
        )
        split_method = "stratified_80_20" if strat is not None else "random_80_20"

    results = {}
    trained_models = {}

    if is_classification:
        # Encode binary/multiclass cleanly
        if y.nunique() == 2:
            y_train = (y_train == y_train.max()).astype(int)
            y_test = (y_test == y_test.max()).astype(int)

        candidates = {
            "baseline_logreg": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=config.RANDOM_SEED)),
            ]),
            "random_forest": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=120, max_depth=8, class_weight="balanced",
                                               random_state=config.RANDOM_SEED, n_jobs=-1)),
            ]),
            "boosted_trees": (
                LGBMClassifier(n_estimators=150, learning_rate=0.05, max_depth=6,
                               class_weight="balanced", random_state=config.RANDOM_SEED, verbose=-1)
                if HAS_LGBM else
                HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=6,
                                               class_weight="balanced", random_state=config.RANDOM_SEED)
            ),
        }

        best_name, best_score = None, -1.0
        for name, model in candidates.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1] if y_train.nunique() == 2 else None
            metrics = {
                "f1": round(float(f1_score(y_test, preds, average="weighted")), 4),
                "recall": round(float(recall_score(y_test, preds, average="weighted")), 4),
            }
            if probs is not None:
                metrics["roc_auc"] = round(float(roc_auc_score(y_test, probs)), 4)
                metrics["pr_auc"] = round(float(average_precision_score(y_test, probs)), 4)
                metrics["brier_score"] = round(float(brier_score_loss(y_test, probs)), 4)
                score = metrics["roc_auc"]
            else:
                score = metrics["f1"]

            results[name] = metrics
            trained_models[name] = model
            if score > best_score:
                best_score, best_name = score, name
    else:
        candidates = {
            "baseline_ridge": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", Ridge(alpha=1.0)),
            ]),
            "random_forest": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("reg", RandomForestRegressor(n_estimators=120, max_depth=8, random_state=config.RANDOM_SEED, n_jobs=-1)),
            ]),
            "boosted_trees": (
                LGBMRegressor(n_estimators=150, learning_rate=0.05, max_depth=6,
                              random_state=config.RANDOM_SEED, verbose=-1)
                if HAS_LGBM else
                HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=6,
                                              random_state=config.RANDOM_SEED)
            ),
        }
        best_name, best_score = None, float("inf")
        for name, model in candidates.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            rmse = float(root_mean_squared_error(y_test, preds))
            results[name] = {
                "rmse": round(rmse, 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "r2": round(float(r2_score(y_test, preds)), 4),
            }
            trained_models[name] = model
            if rmse < best_score:
                best_score, best_name = rmse, name

    # Extract feature importances cleanly from RF or LGBM
    fi = {}
    rf_model = trained_models["random_forest"].steps[-1][1]
    if hasattr(rf_model, "feature_importances_"):
        for col, val in sorted(zip(feature_cols, rf_model.feature_importances_), key=lambda x: -x[1]):
            fi[col] = round(float(val), 4)

    # Save best model & baseline artifact
    joblib.dump(trained_models[best_name], config.MODELS_DIR / "active_risk_model.joblib")
    joblib.dump(trained_models[list(candidates.keys())[0]], config.MODELS_DIR / "baseline_model.joblib")

    metadata = {
        "task_type": "classification" if is_classification else "regression",
        "target_column": target,
        "feature_columns": feature_cols,
        "dropped_leakage_columns": leakage_cols,
        "schema_harmonization": rename_log,
        "split_method": split_method,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model": best_name,
        "engine": "LightGBM" if HAS_LGBM else "HistGradientBoosting (sklearn)",
        "model_comparison": results,
        "feature_importance": fi,
    }
    with open(config.MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def predict_grid_risk(world: dict, weather: dict) -> np.ndarray:
    """Predicts (64, 64) spatial ignition risk probability using the active trained model."""
    model_path = config.MODELS_DIR / "active_risk_model.joblib"
    meta_path = config.MODELS_DIR / "model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        train_and_evaluate()

    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = meta["feature_columns"]

    n_cells = config.GRID_ROWS * config.GRID_COLS
    grid_dict = {
        "elevation": world["elevation"].ravel(),
        "slope": world["slope"].ravel(),
        "aspect_sin": world["aspect_sin"].ravel(),
        "aspect_cos": world["aspect_cos"].ravel(),
        "fuel_load": world["fuel"].ravel(),
        "moisture": world["moisture"].ravel(),
        "dist_to_road": world["dist_to_road"].ravel(),
        "temp_c": np.full(n_cells, float(weather.get("temp_c", 30.0)), dtype=np.float32),
        "humidity_pct": np.full(n_cells, float(weather.get("humidity_pct", 30.0)), dtype=np.float32),
        "wind_speed_ms": np.full(n_cells, float(weather.get("wind_speed_ms", 8.0)), dtype=np.float32),
    }

    # Build feature DataFrame dynamically; unknown features filled with NaN (handled natively!)
    X_grid = pd.DataFrame({
        col: grid_dict.get(col, np.full(n_cells, np.nan, dtype=np.float32))
        for col in feature_cols
    })

    if meta["task_type"] == "classification" and hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_grid)[:, 1]
    else:
        raw = model.predict(X_grid).astype(np.float32)
        pmin, pmax = float(raw.min()), float(raw.max())
        probs = (raw - pmin) / max(pmax - pmin, 1e-6)

    risk_map = probs.reshape(config.GRID_ROWS, config.GRID_COLS).astype(np.float32)
    risk_map[world["water"] > 0.5] = 0.0
    return np.clip(risk_map, 0.0, 1.0)


if __name__ == "__main__":
    meta = train_and_evaluate()
    print(json.dumps(meta, indent=2))
