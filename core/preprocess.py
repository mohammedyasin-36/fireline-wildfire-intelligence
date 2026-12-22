import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.schema_adapter import harmonize_columns, load_any_grid, load_any_tabular


def _latlon_to_rc(lat: float, lon: float) -> tuple[int, int]:
    b = config.BBOX
    r = int(round((b["lat_max"] - lat) / max(b["lat_max"] - b["lat_min"], 1e-6) * (config.GRID_ROWS - 1)))
    c = int(round((lon - b["lon_min"]) / max(b["lon_max"] - b["lon_min"], 1e-6) * (config.GRID_COLS - 1)))
    return max(0, min(config.GRID_ROWS - 1, r)), max(0, min(config.GRID_COLS - 1, c))


def _rasterize_osm(osm_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    roads = np.zeros((config.GRID_ROWS, config.GRID_COLS), dtype=np.float32)
    water = np.zeros((config.GRID_ROWS, config.GRID_COLS), dtype=np.float32)
    assets = np.ones((config.GRID_ROWS, config.GRID_COLS), dtype=np.float32)

    with open(osm_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = {el["id"]: (el["lat"], el["lon"]) for el in data.get("elements", []) if el["type"] == "node"}

    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if el["type"] == "way":
            pts = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            target = roads if "highway" in tags else (water if "waterway" in tags else None)
            if target is not None and len(pts) >= 2:
                for (la1, lo1), (la2, lo2) in zip(pts[:-1], pts[1:]):
                    r1, c1 = _latlon_to_rc(la1, lo1)
                    r2, c2 = _latlon_to_rc(la2, lo2)
                    steps = max(abs(r2 - r1), abs(c2 - c1), 1)
                    for s in range(steps + 1):
                        rr = int(round(r1 + (r2 - r1) * s / steps))
                        cc = int(round(c1 + (c2 - c1) * s / steps))
                        target[rr, cc] = 1.0
        elif el["type"] == "node" and "place" in tags:
            r, c = _latlon_to_rc(el["lat"], el["lon"])
            r0, r1 = max(0, r - 2), min(config.GRID_ROWS, r + 3)
            c0, c1 = max(0, c - 2), min(config.GRID_COLS, c + 3)
            assets[r0:r1, c0:c1] = 100.0

    return roads, water, assets


def _generate_synthetic_world(seed: int = config.RANDOM_SEED) -> dict:
    """Deterministic Nilgiris-style synthetic terrain fallback (clearly labeled SYNTHETIC)."""
    rng = np.random.default_rng(seed)
    R, C = config.GRID_ROWS, config.GRID_COLS
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float32)

    # Twin Nilgiris ridges + valley
    peak1 = 680.0 * np.exp(-(((yy - 18) ** 2) / 180.0 + ((xx - 44) ** 2) / 210.0))
    peak2 = 520.0 * np.exp(-(((yy - 46) ** 2) / 220.0 + ((xx - 20) ** 2) / 160.0))
    ridge = 240.0 * np.sin(xx / 10.0) * np.cos(yy / 12.0)
    noise = gaussian_filter(rng.normal(0, 45, (R, C)), sigma=2.0)
    elevation = (1650.0 + peak1 + peak2 + ridge + noise).astype(np.float32)

    # Winding river valley (natural firebreak + water refill source)
    water = np.zeros((R, C), dtype=np.float32)
    for r in range(R):
        c_river = int(np.clip(32 + 9 * np.sin(r / 8.0), 2, C - 3))
        water[r, c_river - 1:c_river + 1] = 1.0

    # Forest access road network
    roads = np.zeros((R, C), dtype=np.float32)
    for c in range(C):
        r_road = int(np.clip(34 + 6 * np.cos(c / 9.0), 2, R - 3))
        roads[r_road, c] = 1.0
    for r in range(10, 56):
        roads[r, 14] = 1.0

    # High-value settlements / ecological stations
    assets = np.ones((R, C), dtype=np.float32)
    for (vr, vc) in [(12, 50), (50, 48), (16, 12)]:
        assets[vr - 2:vr + 3, vc - 2:vc + 3] = 100.0

    # Vegetation / fuel load (0 on water/roads, rich eucalyptus/shola on hills)
    raw_fuel = gaussian_filter(rng.uniform(0.35, 1.0, (R, C)).astype(np.float32), sigma=1.4)
    fuel = np.clip(raw_fuel, 0.25, 1.0)
    fuel[water > 0.5] = 0.0
    fuel[roads > 0.5] = 0.12

    # Base moisture higher near river
    dist_water = distance_transform_edt(water < 0.5)
    moisture = np.clip(0.18 + 0.55 * np.exp(-dist_water / 5.0), 0.12, 0.85).astype(np.float32)

    return {
        "elevation": elevation,
        "fuel": fuel,
        "moisture": moisture,
        "roads": roads,
        "water": water,
        "asset_value": assets,
        "data_origin": "SYNTHETIC",
    }


def _generate_synthetic_fire_table(world: dict, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Generates realistic spatially-grounded training samples when no historical CSV is present."""
    rng = np.random.default_rng(seed)
    n = 3000
    rows = rng.integers(0, config.GRID_ROWS, size=n)
    cols = rng.integers(0, config.GRID_COLS, size=n)

    elev = world["elevation"][rows, cols]
    slope = world["slope"][rows, cols]
    aspect_sin = world["aspect_sin"][rows, cols]
    aspect_cos = world["aspect_cos"][rows, cols]
    fuel = world["fuel"][rows, cols]
    moisture = world["moisture"][rows, cols]
    dist_road = world["dist_to_road"][rows, cols]

    temp_c = rng.normal(27.5, 5.5, size=n).clip(10, 44)
    humidity_pct = rng.normal(46.0, 18.0, size=n).clip(10, 95)
    wind_speed_ms = rng.gamma(2.2, 3.0, size=n).clip(0.2, 22.0)

    # Physical ignition log-odds (dry fuel + high temp + low humidity + wind + road proximity)
    logit = (
        -3.2
        + 2.4 * fuel
        - 2.8 * moisture
        + 0.09 * (temp_c - 22.0)
        - 0.045 * (humidity_pct - 40.0)
        + 0.12 * wind_speed_ms
        + 0.025 * slope
        + 0.7 * np.exp(-dist_road / 4.0)
        + rng.normal(0, 0.55, size=n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    fire_occurred = (rng.random(n) < prob).astype(int)

    dates = pd.date_range("2024-02-01", periods=n, freq="h")
    df = pd.DataFrame({
        "timestamp": dates,
        "elevation": elev,
        "slope": slope,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
        "fuel_load": fuel,
        "moisture": moisture,
        "dist_to_road": dist_road,
        "temp_c": temp_c,
        "humidity_pct": humidity_pct,
        "wind_speed_ms": wind_speed_ms,
        "fire_occurred": fire_occurred,
    })
    # Inject realistic noise/duplicates to demonstrate preprocessing cleaning
    df.loc[rng.choice(n, size=30, replace=False), "humidity_pct"] = np.nan
    df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    return df


def run_preprocessing() -> dict:
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report = {"grid_shape": [config.GRID_ROWS, config.GRID_COLS], "cell_size_m": config.CELL_SIZE_M}

    # 1. Load real elevation & OSM if downloaded; else official PS1 terrain.csv; else synthetic fallback
    elev_path = config.DATA_RAW_DIR / "elevation_real.npy"
    osm_path = config.DATA_RAW_DIR / "osm_vectors_real.json"
    official_proc = config.BASE_DIR / "data" / "blackout" / "processed"
    official_elev = official_proc / "elevation.npy"

    if elev_path.exists():
        world = _generate_synthetic_world()
        world["elevation"] = load_any_grid(elev_path)
        world["data_origin"] = "REAL_ELEVATION_HYBRID"
        if osm_path.exists():
            roads, water, assets = _rasterize_osm(osm_path)
            world["roads"], world["water"], world["asset_value"] = roads, water, assets
            world["fuel"][water > 0.5] = 0.0
            world["fuel"][roads > 0.5] = 0.12
            world["data_origin"] = "REAL_NILGIRIS"
    elif official_elev.exists():
        elev_arr = np.load(official_elev).astype(np.float32)
        fuel_arr = np.load(official_proc / "fuel.npy").astype(np.float32)
        moist_arr = np.load(official_proc / "moisture.npy").astype(np.float32)
        burnable_arr = np.load(official_proc / "burnable.npy").astype(np.float32) if (official_proc / "burnable.npy").exists() else np.ones_like(elev_arr)
        world = {
            "elevation": elev_arr,
            "fuel": np.where(burnable_arr > 0.5, fuel_arr, 0.0).astype(np.float32),
            "moisture": moist_arr,
            "roads": np.zeros_like(elev_arr, dtype=np.float32),
            "water": np.zeros_like(elev_arr, dtype=np.float32),
            "asset_value": np.where(burnable_arr > 0.5, 1.0, 0.0).astype(np.float32),
            "data_origin": "OFFICIAL_PS1_TERRAIN",
        }
    else:
        world = _generate_synthetic_world()

    # 2. Topographic feature engineering (100m resolution)
    dz_dy, dz_dx = np.gradient(world["elevation"], config.CELL_SIZE_M)
    slope_rad = np.arctan(np.sqrt(dz_dx ** 2 + dz_dy ** 2))
    aspect_rad = np.arctan2(-dz_dy, dz_dx)

    world["slope"] = np.degrees(slope_rad).astype(np.float32)
    world["aspect_sin"] = np.sin(aspect_rad).astype(np.float32)
    world["aspect_cos"] = np.cos(aspect_rad).astype(np.float32)
    world["dist_to_road"] = distance_transform_edt(world["roads"] < 0.5).astype(np.float32)
    world["fuel_dryness"] = (world["fuel"] * (1.0 - world["moisture"])).astype(np.float32)

    # Ensure zero NaNs across all spatial layers
    spatial_keys = ["elevation", "slope", "aspect_sin", "aspect_cos", "fuel", "moisture",
                    "roads", "water", "asset_value", "dist_to_road", "fuel_dryness"]
    nan_fixes = {}
    for k in spatial_keys:
        arr = world[k]
        n_nan = int(np.isnan(arr).sum())
        if n_nan > 0:
            arr = np.nan_to_num(arr, nan=float(np.nanmedian(arr)))
        world[k] = arr.astype(np.float32)
        nan_fixes[k] = n_nan
        np.save(config.DATA_PROCESSED_DIR / f"{k}.npy", world[k])

    report["data_origin"] = world["data_origin"]
    report["spatial_nan_fixes"] = nan_fixes

    # 3. Tabular fire dataset preprocessing (official raw CSV if dropped, else weather/synthetic)
    raw_csvs = [p for p in config.DATA_RAW_DIR.glob("*.csv") if "weather_real" not in p.name and not p.name.startswith("_test_")]
    if raw_csvs:
        df_raw = load_any_tabular(raw_csvs[0])
        report["tabular_source"] = f"REAL ({raw_csvs[0].name})"
    else:
        df_raw = _generate_synthetic_fire_table(world)
        weather_real = config.DATA_RAW_DIR / "weather_real.csv"
        if weather_real.exists():
            wdf, _ = harmonize_columns(load_any_tabular(weather_real))
            wdf = wdf.dropna(subset=[c for c in ["temp_c", "humidity_pct", "wind_speed_ms"] if c in wdf.columns])
            if len(wdf) > 100:
                idx = np.random.default_rng(config.RANDOM_SEED).integers(0, len(wdf), size=len(df_raw))
                for col in ["temp_c", "humidity_pct", "wind_speed_ms"]:
                    if col in wdf.columns:
                        df_raw[col] = wdf[col].iloc[idx].values
                report["tabular_source"] = "REAL_WEATHER + SYNTHETIC_LABELS"
            else:
                report["tabular_source"] = "SYNTHETIC"
        else:
            report["tabular_source"] = "SYNTHETIC"

    rows_before = len(df_raw)
    df_clean, rename_log = harmonize_columns(df_raw)
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before - len(df_clean)

    missing_before = int(df_clean.isna().sum().sum())
    for col in df_clean.select_dtypes(include=[np.number]).columns:
        if df_clean[col].isna().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # Physical range clamping
    if "humidity_pct" in df_clean.columns:
        df_clean["humidity_pct"] = df_clean["humidity_pct"].clip(0.0, 100.0)
    if "slope" in df_clean.columns:
        df_clean["slope"] = df_clean["slope"].clip(0.0, 85.0)

    out_table = config.DATA_PROCESSED_DIR / "train_table.csv"
    df_clean.to_csv(out_table, index=False)

    report.update({
        "tabular_rows_before": int(rows_before),
        "tabular_rows_after": int(len(df_clean)),
        "duplicates_removed": int(duplicates_removed),
        "missing_values_imputed": int(missing_before),
        "schema_harmonization": rename_log,
        "columns": list(df_clean.columns),
    })
    with open(config.DATA_PROCESSED_DIR / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def load_processed_world() -> dict:
    if not (config.DATA_PROCESSED_DIR / "elevation.npy").exists():
        run_preprocessing()
    keys = ["elevation", "slope", "aspect_sin", "aspect_cos", "fuel", "moisture",
            "roads", "water", "asset_value", "dist_to_road", "fuel_dryness"]
    world = {k: np.load(config.DATA_PROCESSED_DIR / f"{k}.npy").astype(np.float32) for k in keys}
    rep_path = config.DATA_PROCESSED_DIR / "preprocessing_report.json"
    if rep_path.exists():
        world["report"] = json.loads(rep_path.read_text(encoding="utf-8"))
    return world


if __name__ == "__main__":
    rep = run_preprocessing()
    print(json.dumps(rep, indent=2))
