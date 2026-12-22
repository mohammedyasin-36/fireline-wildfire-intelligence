"""Stage 2 (building our solution.txt) Data Preprocessing Engine Test Suite.

Tests every requirement across 2A (Terrain), 2B (Weather), 2C (Thermal),
2D (8-column Data Quality Report), processed outputs, and raw-file immutability.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_audit import OFFICIAL_FILES
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    BLACKOUT_PROCESSED_DIR,
    clean_core_weather,
    clean_historical_transitions,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
    run_stage2_preprocessing,
)


def _raw_csv_hashes() -> dict[str, str]:
    return {
        rel: hashlib.sha256((BLACKOUT_DIR / rel).read_bytes()).hexdigest()
        for _, rel in OFFICIAL_FILES
    }


def test_stage2a_terrain_preprocessing():
    terrain, audit = load_and_clean_terrain()
    assert audit["raw_rows"] == 4186
    assert audit["duplicates_removed"] == 90
    assert audit["clean_cells"] == 4096
    assert audit["elevation_ft_converted"] == 186
    assert audit["fuel_sentinels_cleaned"] == 71
    assert audit["fuel_nans_imputed"] == 70
    assert audit["moisture_nans_imputed"] == 130

    # All required Stage 2A spatial arrays & derived features
    for key in (
        "elev", "fuel", "moist", "dz_dr", "dz_dc", "slope_rad",
        "slope_deg", "aspect_sin", "aspect_cos", "fuel_dryness",
        "land_cover_code", "fuel_missing_mask", "moisture_missing_mask",
    ):
        arr = terrain[key]
        assert arr.shape == (64, 64), f"Wrong shape for {key}: {arr.shape}"
        assert not np.isnan(arr).any(), f"NaN found in {key}"

    # Verify missing fuel sentinels were preserved as indicators & NOT replaced with 0!
    f_miss = terrain["fuel_missing_mask"] == 1
    assert int(f_miss.sum()) == 70
    assert (terrain["fuel"][f_miss] > 0.05).all(), "Missing fuel must not be zero-filled!"
    assert int(terrain["moisture_missing_mask"].sum()) == 130

    # Land-cover categorical encodings
    assert set(np.unique(terrain["land_cover_code"]).tolist()) == {0, 1, 2, 3}
    oh_sum = sum(terrain["land_cover_onehot"].values())
    assert np.allclose(oh_sum, 1.0)
    print("[PASS] 2A. Terrain dedup, ft->m, missingness flags, gradients, & land-cover encoding verified")


def test_stage2b_weather_preprocessing():
    cw, cw_aud = clean_core_weather()
    assert cw_aud["raw_rows"] == 1571
    assert cw_aud["duplicates_removed"] == 35
    assert cw_aud["unique_rows"] == 1536
    assert cw_aud["kmh_converted_to_ms"] == 794
    assert cw_aud["missing_speed_rows"] == 75
    assert cw_aud["valid_rows"] == 1461
    assert int(cw["speed_missing"].sum()) == 75
    assert (cw["speed_ms"].dropna() >= 0.0).all() and (cw["speed_ms"].dropna() <= 35.0).all()
    assert (cw["station_row"] >= 0).all() and (cw["station_row"] < 64).all()

    wp, wp_aud = clean_weather_packets()
    assert wp_aud["raw_rows"] == 4087
    assert wp_aud["duplicates_removed"] == 171
    assert wp_aud["kmh_converted_to_ms"] == 1972
    assert wp_aud["valid_wind_vector_rows"] == 3255
    for col in ("speed_missing", "dir_missing", "temp_missing", "hum_missing", "is_valid_wind_vector", "station_row", "station_col"):
        assert col in wp.columns
    assert (wp["speed_ms"].dropna() >= 0.0).all() and (wp["speed_ms"].dropna() <= 35.0).all()
    assert (wp["wind_from_deg"].dropna() >= 0.0).all() and (wp["wind_from_deg"].dropna() <= 360.0).all()
    assert (wp["temp_c"].dropna() >= -10.0).all() and (wp["temp_c"].dropna() <= 60.0).all()
    assert (wp["humidity_pct"].dropna() >= 0.0).all() and (wp["humidity_pct"].dropna() <= 100.0).all()
    print("[PASS] 2B. Core weather & packet units, physical bounds, coordinates & flags verified")


def test_stage2c_thermal_and_transitions():
    tp, tp_aud = clean_thermal_packets()
    assert tp_aud["raw_rows"] == 60533
    assert tp_aud["duplicates_removed"] == 1354
    assert tp_aud["pct_converted_to_fraction"] > 27000
    assert "is_valid" in tp.columns and "thermal_invalid_or_missing" in tp.columns
    assert int(tp["is_valid"].sum()) == tp_aud["valid_packets"]
    valid_vals = tp.loc[tp["is_valid"] == 1, "val"]
    assert (valid_vals >= 0.0).all() and (valid_vals <= 1.0).all()
    assert tp.loc[tp["is_valid"] == 0, "val"].isna().all()

    ht, ht_aud = clean_historical_transitions()
    assert ht_aud["raw_rows"] == 12120
    assert ht_aud["duplicates_removed"] == 120
    assert ht_aud["unique_rows"] == 12000
    assert int(ht["moisture_missing"].sum()) == 300
    assert not ht["moisture"].isna().any()
    print("[PASS] 2C. Thermal unit/range enforcement & transition deduplication verified")


def test_stage2d_outputs_quality_report_and_raw_immutability():
    before = _raw_csv_hashes()
    summary = run_stage2_preprocessing()
    after = _raw_csv_hashes()
    assert before == after, "Raw official CSVs must remain byte-for-byte unchanged!"

    dq_csv = config.BASE_DIR / "reports" / "data_quality_report.csv"
    assert dq_csv.exists()
    df = pd.read_csv(dq_csv)
    expected_cols = [
        "data_source", "total_rows", "duplicate_rows", "missing_values",
        "invalid_values", "unit_conversions", "rejected_observations", "valid_observations",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 10, f"Expected all 10 official datasets in report, got {len(df)}"

    # Verify processed artifacts exist and are clean
    for fname in (
        "elevation.npy", "fuel.npy", "moisture.npy", "dz_dr.npy", "dz_dc.npy",
        "slope_deg.npy", "aspect_sin.npy", "aspect_cos.npy", "fuel_dryness.npy",
        "land_cover_code.npy", "burnable.npy", "fuel_missing_mask.npy",
        "moisture_missing_mask.npy", "terrain_clean.csv", "weather_reference_clean.csv",
        "historical_transitions_clean.csv", "weather_packets_clean.csv", "thermal_packets_clean.csv",
    ):
        p = BLACKOUT_PROCESSED_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing processed output: {p}"
    print(f"[PASS] 2D. Stage 2 complete: 10-row data_quality_report.csv, {len(list(BLACKOUT_PROCESSED_DIR.iterdir()))} clean artifacts & raw immutability verified")


if __name__ == "__main__":
    test_stage2a_terrain_preprocessing()
    test_stage2b_weather_preprocessing()
    test_stage2c_thermal_and_transitions()
    test_stage2d_outputs_quality_report_and_raw_immutability()
    print("\nALL STAGE 2 PREPROCESSING GATES PASSED!")
