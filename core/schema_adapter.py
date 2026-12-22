import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
import config

# Semantic regex map: matches unknown 12th-hour column names to canonical schema
SEMANTIC_MAP = {
    "temp_c":        r"(temp|t2m|air_temp|temperature)",
    "humidity_pct":  r"(hum|rh|relative_humidity|rel_hum)",
    "wind_speed_ms": r"(wind_speed|wspd|wind_vel|ws_10m|wind$)",
    "wind_dir_deg":  r"(wind_dir|wdir|wd_10m|wind_angle)",
    "precipitation": r"(precip|rain|rainfall|prcp)",
    "moisture":      r"(moist|soil_moist|fuel_moist|smc|ffmc|dmc)",
    "elevation":     r"(elev|dem|alt|altitude|height)",
    "slope":         r"(slope|grad|steepness)",
    "fuel_load":     r"(fuel|ndvi|veg|vegetation|canopy|biomass)",
    "dist_to_road":  r"(road|dist_road|road_dist)",
    "lat":           r"(^lat$|latitude)",
    "lon":           r"(^lon$|^lng$|longitude)",
    "timestamp":     r"(time|date|datetime|timestamp)",
}

LEAKAGE_PATTERNS = r"(burned_area|fire_size|putout|containment_time|damage|extinguish|final_area)"


def load_any_tabular(path: Path) -> pd.DataFrame:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                for v in raw.values():
                    if isinstance(v, list):
                        return pd.json_normalize(v)
            return pd.json_normalize(raw)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported tabular format: {ext}")


def load_any_grid(path: Path) -> np.ndarray:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        arr = np.load(path).astype(np.float32)
    elif ext in (".tif", ".tiff"):
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
    elif ext == ".csv":
        arr = pd.read_csv(path, header=None).values.astype(np.float32)
    else:
        raise ValueError(f"Unsupported grid format: {ext}")

    if arr.ndim > 2:
        arr = arr[0]
    if arr.shape != (config.GRID_ROWS, config.GRID_COLS):
        zy = config.GRID_ROWS / arr.shape[0]
        zx = config.GRID_COLS / arr.shape[1]
        arr = zoom(arr, (zy, zx), order=1).astype(np.float32)
    return arr


def harmonize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Semantically renames unknown incoming columns and normalizes physical units."""
    rename_log = {}
    new_cols = {}
    for col in df.columns:
        low = str(col).strip().lower()
        for canonical, pattern in SEMANTIC_MAP.items():
            if re.search(pattern, low) and canonical not in new_cols.values():
                new_cols[col] = canonical
                rename_log[col] = canonical
                break

    df = df.rename(columns=new_cols).copy()

    # Auto unit normalization
    if "temp_c" in df.columns and pd.api.types.is_numeric_dtype(df["temp_c"]):
        if df["temp_c"].dropna().median() > 150:
            df["temp_c"] = df["temp_c"] - 273.15
            rename_log["unit_fix_temp"] = "Kelvin -> Celsius"
    if "humidity_pct" in df.columns and pd.api.types.is_numeric_dtype(df["humidity_pct"]):
        if df["humidity_pct"].dropna().max() <= 1.05:
            df["humidity_pct"] = df["humidity_pct"] * 100.0
            rename_log["unit_fix_humidity"] = "Fraction -> Percent"
    if "wind_speed_ms" in df.columns and pd.api.types.is_numeric_dtype(df["wind_speed_ms"]):
        if df["wind_speed_ms"].dropna().max() > 45.0:
            df["wind_speed_ms"] = df["wind_speed_ms"] / 3.6
            rename_log["unit_fix_wind"] = "km/h -> m/s"

    return df, rename_log


def detect_leakage_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    return [
        c for c in df.columns
        if c != target_col and re.search(LEAKAGE_PATTERNS, str(c).lower())
    ]


def infer_target_column(df: pd.DataFrame) -> str:
    """Auto-detects target column when an unknown 12th-hour dataset is uploaded (skips leakage columns)."""
    target_patterns = r"(fire_occurred|ignition|target|label|risk_class|risk_score|severity|spread|^fire$)"
    for col in df.columns:
        low = str(col).lower()
        if re.search(LEAKAGE_PATTERNS, low):
            continue
        if re.search(target_patterns, low):
            return col
    non_leak = [c for c in df.columns if not re.search(LEAKAGE_PATTERNS, str(c).lower())]
    return non_leak[-1] if non_leak else df.columns[-1]
