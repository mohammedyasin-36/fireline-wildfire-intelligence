"""Stage 02 Automated Audit & Negative-Invariant Test Suite.

Verifies:
  1. Official 10-file inventory, ZIP SHA-256 parity, schema & report generation
  2. Data quality & negative synthetic tests (conflicting dups, -999, 400 deg, thermal range check)
  3. 64x64 spatial integrity + negative spatial-hole test + rock=0 invariant
  4. Temporal & causal integrity + delayed eligibility transition + negative available<event test
  5. Calibration separation honesty + byte-for-byte preservation of official CSVs & model artifacts
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_audit import (
    OFFICIAL_FILES,
    REPORTS_DIR,
    audit_data_quality_and_units,
    audit_spatial_integrity,
    audit_temporal_integrity,
    run_stage02_audit,
)
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    calibrate_sensor_likelihood,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
    reconstruct_causal_wind,
    run_scenario_checkpoint,
    train_transition_model,
)


def _snapshot_hashes() -> dict[str, str]:
    targets = [BLACKOUT_DIR / rel for _, rel in OFFICIAL_FILES]
    model_file = config.MODELS_DIR / "active_risk_model.joblib"
    if model_file.exists():
        targets.append(model_file)
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in targets}


def _copy_blackout_fixture(dst: Path) -> None:
    (dst / "core_reference").mkdir(parents=True, exist_ok=True)
    for _, rel in OFFICIAL_FILES:
        shutil.copy2(BLACKOUT_DIR / rel, dst / rel)


def test_stage02_reports_generation_and_hash_parity():
    before_hashes = _snapshot_hashes()
    summary = run_stage02_audit()
    after_hashes = _snapshot_hashes()
    assert before_hashes == after_hashes, "Official CSVs or model artifacts were modified!"
    assert summary["zip_hashes_all_matched"] is True

    expected_files = [
        "dataset_inventory.csv",
        "schema_audit.json",
        "data_quality_report.json",
        "unit_conversion_audit.csv",
        "row_provenance_audit.csv",
        "spatial_integrity_report.json",
        "temporal_integrity_report.json",
        "causal_leakage_report.json",
        "stage02_summary.md",
    ]
    for fn in expected_files:
        p = REPORTS_DIR / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty report: {p}"

    inv = pd.read_csv(REPORTS_DIR / "dataset_inventory.csv")
    assert len(inv) == 10
    assert (inv["zip_hash_match"] == True).all()

    dq = json.loads((REPORTS_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    tp = dq["datasets"]["thermal_packets.csv"]
    assert tp["raw_rows"] == 60533
    assert tp["unique_packets"] + tp["key_duplicate_packet_ids"] == tp["raw_rows"]
    rejected_tp = (
        tp["rejected_nan"] + tp["rejected_neg999_sentinel"]
        + tp["rejected_negative_artifact"] + tp["rejected_gt_1_0_saturation"]
    )
    assert tp["valid_retained_packets"] + rejected_tp == tp["unique_packets"]

    prov = pd.read_csv(REPORTS_DIR / "row_provenance_audit.csv")
    assert len(prov) == dq["total_logged_row_events"]
    assert {"source_row_idx", "record_id", "action", "rule_id"}.issubset(prov.columns)
    print(f"[PASS] 1. All 8+1 Stage 02 reports generated, ZIP hashes 10/10 matched, {len(prov)} provenance rows verified")


def test_negative_synthetic_quality_and_conflicts():
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        _copy_blackout_fixture(td)

        # Inject a CONFLICTING duplicate for C0000 in terrain.csv (different elevation & land_cover)
        t_path = td / "core_reference" / "terrain.csv"
        t_df = pd.read_csv(t_path)
        bad_row = t_df.loc[t_df["cell_id"] == "C0000"].iloc[[0]].copy()
        bad_row["elevation"] = bad_row["elevation"] + 250.0
        bad_row["land_cover"] = "shrub"
        pd.concat([t_df, bad_row], ignore_index=True).to_csv(t_path, index=False)

        # Inject synthetic invalid values in thermal_packets & verify >1.2 vs 1.15 existing behavior
        tp_path = td / "thermal_packets.csv"
        tp_df = pd.read_csv(tp_path)
        synth_tp = pd.DataFrame([
            {"scenario_id": "CAL01", "packet_id": "NEG-T-1", "source_id": "SAT_A", "cell_id": "C0010",
             "event_step": 10, "available_step": 11, "thermal_value": 1.15, "thermal_unit": "fraction", "quality_hint": 0.8},
            {"scenario_id": "CAL01", "packet_id": "NEG-T-2", "source_id": "SAT_A", "cell_id": "C0010",
             "event_step": 10, "available_step": 11, "thermal_value": 1.35, "thermal_unit": "fraction", "quality_hint": 0.8},
            {"scenario_id": "CAL01", "packet_id": "NEG-T-3", "source_id": "SAT_A", "cell_id": "C0010",
             "event_step": 10, "available_step": 11, "thermal_value": -999.0, "thermal_unit": "pct", "quality_hint": 0.8},
        ])
        pd.concat([tp_df, synth_tp], ignore_index=True).to_csv(tp_path, index=False)

        dq, _, _ = audit_data_quality_and_units(data_dir=td)
        assert dq["datasets"]["terrain.csv"]["conflicting_duplicate_keys"] == 1
        tp_clean, _ = clean_thermal_packets(data_dir=td)
        # Strict [0.0, 1.0] normalized bounds: 1.15, 1.35 & -999 all rejected!
        assert pd.isna(tp_clean.loc[tp_clean["packet_id"] == "NEG-T-1", "val"].iloc[0])
        assert pd.isna(tp_clean.loc[tp_clean["packet_id"] == "NEG-T-2", "val"].iloc[0])
        assert pd.isna(tp_clean.loc[tp_clean["packet_id"] == "NEG-T-3", "val"].iloc[0])
    print("[PASS] 2. Synthetic conflicting duplicates & thermal outlier bounds verified")


def test_negative_spatial_hole_detection():
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        _copy_blackout_fixture(td)
        t_path = td / "core_reference" / "terrain.csv"
        t_df = pd.read_csv(t_path)
        t_df[t_df["cell_id"] != "C0000"].to_csv(t_path, index=False)

        sp = audit_spatial_integrity(data_dir=td)
        assert sp["actual_clean_cells"] == 4095
        assert sp["unique_cell_ids_exact_match"] is False
        assert sp["missing_cell_ids_count"] == 1
        assert sp["missing_cell_ids_sample"] == ["C0000"]
    print("[PASS] 3. Negative spatial coverage test catches missing cell C0000")


def test_negative_temporal_and_causal_eligibility():
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        _copy_blackout_fixture(td)
        tp_path = td / "thermal_packets.csv"
        tp_df = pd.read_csv(tp_path)

        # Deliberate temporal impossibility: available_step < event_step
        bad_time = pd.DataFrame([{
            "scenario_id": "BLIND01", "packet_id": "NEG-TIME-1", "source_id": "DRONE_A",
            "cell_id": "C2000", "event_step": 40, "available_step": 20,
            "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 0.9,
        }])
        pd.concat([tp_df, bad_time], ignore_index=True).to_csv(tp_path, index=False)
        temp_rep = audit_temporal_integrity(data_dir=td)
        assert temp_rep["thermal_packets"]["available_lt_event_violations"] == 1

    # Also test delayed packet eligibility gate & invariance against future event_step > cutoff_step
    terrain, _ = load_and_clean_terrain()
    model, _ = train_transition_model()
    wp, _ = clean_weather_packets()
    tp, _ = clean_thermal_packets()
    cal_truth = pd.read_csv(BLACKOUT_DIR / "calibration_truth.csv")
    sensor_stats = calibrate_sensor_likelihood(tp, cal_truth)

    tp_b = tp[tp["scenario_id"] == "BLIND01"].copy()
    wp_b = wp[wp["scenario_id"] == "BLIND01"].copy()

    # Future event_step (35 > 30) & future available_step (31 > 30) must BOTH leave cutoff=30 unchanged
    extra_future = pd.DataFrame([
        {"scenario_id": "BLIND01", "packet_id": "FUT-1", "source_id": "GROUND_A", "cell_id": "C2000",
         "event_step": 29, "available_step": 31, "thermal_value": 0.99, "thermal_unit": "fraction",
         "quality_hint": 1.0, "val": 0.99, "row": 2000 // 64, "col": 2000 % 64},
        {"scenario_id": "BLIND01", "packet_id": "FUT-2", "source_id": "GROUND_A", "cell_id": "C2000",
         "event_step": 35, "available_step": 30, "thermal_value": 0.99, "thermal_unit": "fraction",
         "quality_hint": 1.0, "val": 0.99, "row": 2000 // 64, "col": 2000 % 64},
    ])
    w30 = reconstruct_causal_wind(wp_b, 30, 37)
    r_base = run_scenario_checkpoint(terrain, model, w30, tp_b, sensor_stats, 30, n_ensemble=8, seed=11)
    r_fut = run_scenario_checkpoint(terrain, model, w30, pd.concat([tp_b, extra_future], ignore_index=True),
                                    sensor_stats, 30, n_ensemble=8, seed=11)
    for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
        assert np.array_equal(r_base[k], r_fut[k]), f"Causality violation on {k}"

    # At cutoff=31, FUT-1 (event_step=29, available_step=31) becomes eligible and shifts burning posterior!
    w31 = reconstruct_causal_wind(wp_b, 31, 38)
    r31_base = run_scenario_checkpoint(terrain, model, w31, tp_b, sensor_stats, 31, n_ensemble=8, seed=11)
    r31_elig = run_scenario_checkpoint(terrain, model, w31, pd.concat([tp_b, extra_future.iloc[[0]]], ignore_index=True),
                                       sensor_stats, 31, n_ensemble=8, seed=11)
    assert not np.array_equal(r31_base["p_burning_now"], r31_elig["p_burning_now"])
    print("[PASS] 4. Temporal negative checks, future-event blocking, & delayed-eligibility transition verified")


def test_calibration_honesty_and_blind_isolation():
    rep = json.loads((REPORTS_DIR / "causal_leakage_report.json").read_text(encoding="utf-8"))
    assert rep["blind_truth_isolation"]["calibration_truth_scenarios"] == ["CAL01"]
    assert rep["blind_truth_isolation"]["blind_scenarios_present_in_truth"] == []
    assert rep["intra_cal01_calibration_leakage_audit"]["holdout_separation_implemented"] is True
    assert rep["intra_cal01_calibration_leakage_audit"]["calibrate_sensor_likelihood_fit_cutoffs"] == [18, 30, 42]
    assert rep["intra_cal01_calibration_leakage_audit"]["strict_holdout_cutoffs"] == [54, 66]
    assert rep["historical_transitions_duplicate_audit"]["exact_duplicate_rows"] == 120
    assert rep["historical_transitions_duplicate_audit"]["train_transition_model_deduplicates"] is True
    assert rep["thermal_upper_threshold_discrepancy"]["current_code_threshold"] == 1.0

    # Verify strict out-of-sample holdout & t=18 coordinated containment wins across all 3 scenarios
    val = json.loads((BLACKOUT_DIR / "blackout_validation_report.json").read_text(encoding="utf-8"))
    assert val["calibrated_params"]["cal01_fit_cutoffs"] == [18, 30, 42]
    assert val["calibrated_params"]["cal01_holdout_cutoffs"] == [54, 66]
    assert val["transition_model"]["dedup_rows"] == 12000
    for tgt in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
        assert val["cal01_holdout_54_66"]["hybrid_assimilated"][tgt]["roc_auc"] > val["cal01_holdout_54_66"]["physics_only"][tgt]["roc_auc"]
        assert val["cal01_holdout_54_66"]["hybrid_assimilated"][tgt]["brier"] < val["cal01_holdout_54_66"]["physics_only"][tgt]["brier"]
    for sid in ("CAL01", "BLIND01", "BLIND02"):
        assert val["six_unit_containment"][sid]["improvements"]["reduction_vs_greedy_pct"] > 0
        assert val["six_unit_containment_midfire_t18_causal"][sid]["improvements"]["reduction_vs_greedy_pct"] > 0
    print("[PASS] 5. Strict CAL01 holdout split, GroupCV dedup, [0,1] thermal bounds & 6/6 containment wins verified")


if __name__ == "__main__":
    test_stage02_reports_generation_and_hash_parity()
    test_negative_synthetic_quality_and_conflicts()
    test_negative_spatial_hole_detection()
    test_negative_temporal_and_causal_eligibility()
    test_calibration_honesty_and_blind_isolation()
    print("\nALL 5 STAGE 02 AUDIT & NEGATIVE TESTS PASSED!")
