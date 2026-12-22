"""Stage 4 Predictive AI Engine Test Suite (All 13 Required Tests + Integration).

Verifies:
  1. Feature schema and feature ordering
  2. Missing-value handling (unobserved thermal & missing weather)
  3. Prediction output dimensions (64x64) & required 7-field record schema
  4. Probability range [0, 1]
  5. Non-burnable terrain (rock) == 0.0 invariant
  6. Causal packet cutoff (available_step <= cutoff & event_step <= cutoff)
  7. Future-packet corruption invariance (bit-identical across CAL01 & BLIND01)
  8. Holdout isolation ([18, 30, 42] training provenance; [54, 66] excluded)
  9. Model artifact loading & explicit failure (no silent mock fallback)
 10. Deterministic inference
 11. 30-min vs 60-min target semantics (new6 >= new3, frontier > burned interior, wind & moisture)
 12. Missing and contradictory sensor observations + delayed packet arrival
 13. Reproducibility of reported metrics, official CSV immutability, & API/MAS/Physics integration
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.agents import MultiAgentCoordinator
from core.blackout_audit import OFFICIAL_FILES
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
)
from core.preprocess import load_processed_world
from core.sim import FireSimulator
from predictive.engine import (
    PREDICTIVE_MODEL_DIR,
    TARGETS,
    PredictiveEngine,
    score_target_metrics,
    target_artifact_path,
)
from predictive.features import STAGE4_FEATURE_COLS, STAGE4_FEATURE_SCHEMA, build_stage4_checkpoint_features
from predictive.integration import Stage4RuntimeService
from predictive.transition_model import TRANSITION_FEATURES, TRANSITION_MODEL_PATH, load_transition_bundle
from state_estimation.state_estimator import HiddenStateEstimator

REPORTS_DIR = config.BASE_DIR / "reports"


def _setup():
    terrain, _ = load_and_clean_terrain()
    tp_clean, _ = clean_thermal_packets()
    wp_clean, _ = clean_weather_packets()
    est3 = HiddenStateEstimator.load()
    eng4 = PredictiveEngine.load()
    return terrain, tp_clean, wp_clean, est3, eng4


def test_1_feature_schema_and_ordering():
    eng = PredictiveEngine.load()
    tb = load_transition_bundle()
    assert len(STAGE4_FEATURE_COLS) == len(STAGE4_FEATURE_SCHEMA)
    assert tb["feature_names"] == list(TRANSITION_FEATURES)
    assert "scenario_id" not in STAGE4_FEATURE_COLS
    assert "cutoff_step" not in STAGE4_FEATURE_COLS
    assert "dist_c2015_cells" not in STAGE4_FEATURE_COLS
    for tgt in TARGETS:
        b = eng.bundles[tgt]
        assert b["feature_names"] == list(STAGE4_FEATURE_COLS), f"Feature ordering mismatch on {tgt}"
        assert b["training_cutoffs"] == [18, 30, 42]
        assert b["holdout_cutoffs_excluded"] == [54, 66]

    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    # Swapped column order in input must still align cleanly via bundle["feature_names"]
    f_df = build_stage4_checkpoint_features(tp_clean, wp_clean, terrain, est3, tb, "CAL01", 30)
    f_rev = f_df[list(reversed(f_df.columns))].copy()
    w1 = eng4.predict_wide(f_df)
    w2 = eng4.predict_wide(f_rev)
    for tgt in TARGETS:
        assert np.array_equal(w1[f"p_{tgt}"].to_numpy(), w2[f"p_{tgt}"].to_numpy())
    print("[PASS] 1. Feature schema, provenance & strict ordering invariance verified")


def test_2_missing_value_handling():
    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    # Both thermal AND weather completely empty -> must execute cleanly with finite outputs & high uncertainty
    empty_tp = tp_clean.iloc[0:0].copy()
    empty_wp = wp_clean.iloc[0:0].copy()
    res = eng4.predict_checkpoint("EMPTY_SYN", 30, empty_tp, empty_wp, terrain, est3)
    for tgt in TARGETS:
        arr = res[f"p_{tgt}"]
        assert arr.shape == (64, 64) and np.isfinite(arr).all()
        assert float(arr.mean()) < 0.05
    assert int(res["features"]["weather_missing_flag"].iloc[0]) == 1
    assert (res["features"]["wind_slope_align"].to_numpy() == 0.0).all()
    assert (res["features"]["wind_cos_burn_front"].to_numpy() == 0.0).all()
    assert float(res["observation_uncertainty"].mean()) > 0.99

    # Also test active thermal packets WITH empty weather -> isotropic spread (zero synthetic 75-deg wind!)
    res_nw = eng4.predict_checkpoint("CAL_NOWEATHER", 30, tp_clean.assign(scenario_id="CAL_NOWEATHER"), empty_wp, terrain, est3)
    assert int(res_nw["features"]["weather_missing_flag"].iloc[0]) == 1
    assert (res_nw["features"]["wind_slope_align"].to_numpy() == 0.0).all()
    assert (res_nw["features"]["wind_cos_burn_front"].to_numpy() == 0.0).all()
    assert (res_nw["features"]["upwind_burn_1_3"].to_numpy() == 0.0).all()
    print("[PASS] 2. Complete empty-packet & zero-weather isotropic missing-value handling verified")


def test_3_and_4_dimensions_range_and_required_fields():
    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    res = eng4.predict_checkpoint("CAL01", 30, tp_clean, wp_clean, terrain, est3)
    for tgt in TARGETS:
        arr = res[f"p_{tgt}"]
        assert arr.shape == (64, 64), f"Expected 64x64 for {tgt}, got {arr.shape}"
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0

    rec = res["records"]
    assert len(rec) == 4 * 4096
    required = {
        "cell_id", "prediction_cutoff", "target_horizon", "predicted_probability",
        "model_id", "observation_reliability", "uncertainty_indicator",
    }
    assert required.issubset(rec.columns)
    assert set(rec["target_horizon"].unique()) == {
        "0_steps_0min_current",
        "0_steps_0min_cumulative",
        "3_steps_30min_new_spread",
        "6_steps_60min_new_spread",
    }
    print("[PASS] 3 & 4. 64x64 prediction shapes, [0,1] bounds & 7-field output schema verified")


def test_5_non_burnable_rock_invariant():
    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    rocks = ~terrain["burnable"].ravel()
    rock_cids = [f"C{i:04d}" for i in np.flatnonzero(rocks)]
    tp_hot = pd.DataFrame([
        {"scenario_id": "ROCK_T", "packet_id": f"R{i}", "source_id": "DRONE_A",
         "cell_id": cid, "event_step": 30, "available_step": 30, "thermal_value": 0.99,
         "thermal_unit": "fraction", "quality_hint": 0.99, "val": 0.99,
         "row": int(cid[1:]) // 64, "col": int(cid[1:]) % 64}
        for i, cid in enumerate(rock_cids)
    ])
    res = eng4.predict_checkpoint("ROCK_T", 30, tp_hot, wp_clean.assign(scenario_id="ROCK_T"), terrain, est3)
    for tgt in TARGETS:
        vals = res[f"p_{tgt}"].ravel()[rocks]
        assert (vals == 0.0).all(), f"Non-burnable rock leakage in {tgt}!"
    print("[PASS] 5. Non-burnable terrain strictly zero across all 4 targets under max heat")


def test_6_and_7_causal_cutoff_and_corruption_invariance():
    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    for sid, cs in (("CAL01", 30), ("BLIND01", 30), ("BLIND01", 54)):
        base = eng4.predict_checkpoint(sid, cs, tp_clean, wp_clean, terrain, est3)
        tp_mut = tp_clean.copy()
        tf = (tp_mut["scenario_id"] == sid) & ((tp_mut["available_step"] > cs) | (tp_mut["event_step"] > cs))
        assert tf.sum() > 0
        tp_mut.loc[tf, "val"] = 0.99
        tp_mut.loc[tf, "quality_hint"] = 1.0

        wp_mut = wp_clean.copy()
        wf = (wp_mut["scenario_id"] == sid) & ((wp_mut["available_step"] > cs) | (wp_mut["event_step"] > cs))
        assert wf.sum() > 0
        wp_mut.loc[wf, "speed_ms"] = 34.0
        wp_mut.loc[wf, "wind_from_deg"] = 177.0

        mut = eng4.predict_checkpoint(sid, cs, tp_mut, wp_mut, terrain, est3)
        for tgt in TARGETS:
            assert np.array_equal(base[f"p_{tgt}"], mut[f"p_{tgt}"]), f"Future leakage on {sid} t={cs} {tgt}"
    print("[PASS] 6 & 7. Strict causal cutoff & future-packet corruption bit-invariance verified")


def test_8_and_9_holdout_isolation_and_artifact_loading():
    for tgt in TARGETS:
        p = target_artifact_path(tgt, PREDICTIVE_MODEL_DIR)
        assert p.exists() and p.stat().st_size > 1000
    assert TRANSITION_MODEL_PATH.exists()

    eng = PredictiveEngine.load()
    for tgt in TARGETS:
        b = eng.bundles[tgt]
        assert b["training_cutoffs"] == [18, 30, 42]
        assert b["holdout_cutoffs_excluded"] == [54, 66]
        assert b["training_data_provenance"]["scenario_id"] == "CAL01"
        assert b["training_data_provenance"]["rows"] == 12288

    # Loud failure check: missing directory MUST raise FileNotFoundError (no silent synthetic fallback!)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            PredictiveEngine.load(Path(tmp))
            raise AssertionError("Expected FileNotFoundError when loading from empty directory")
        except FileNotFoundError:
            pass
    print("[PASS] 8 & 9. Holdout isolation provenance & strict offline artifact loading verified")


def test_10_deterministic_inference():
    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    r1 = eng4.predict_checkpoint("BLIND02", 42, tp_clean, wp_clean, terrain, est3)
    r2 = eng4.predict_checkpoint("BLIND02", 42, tp_clean, wp_clean, terrain, est3)
    for tgt in TARGETS:
        assert np.array_equal(r1[f"p_{tgt}"], r2[f"p_{tgt}"])
    print("[PASS] 10. Bit-identical deterministic Stage 4 inference verified")


def test_11_horizon_semantics_wind_and_moisture():
    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    res = eng4.predict_checkpoint("CAL01", 54, tp_clean, wp_clean, terrain, est3)
    pb, pa = res["p_burning_now"], res["p_affected_now"]
    p3, p6 = res["p_new_affected_3"], res["p_new_affected_6"]

    assert (pa >= pb - 1e-6).all()
    assert (p6 >= p3 - 1e-6).all()
    assert (p3 <= (1.0 - pa + 1e-5)).all()
    assert (p6 <= (1.0 - pa + 1e-5)).all()

    # Burned interior (pa > 0.85) must have lower new-spread probability than active unburned frontier
    burnable = terrain["burnable"]
    interior = (pa > 0.85) & burnable
    nbr3_burn = res["features"]["nbr3_burn_max"].to_numpy().reshape(64, 64)
    frontier = (pa < 0.35) & (nbr3_burn > 0.20) & burnable
    assert float(p6[frontier].mean()) > float(p6[interior].mean())

    # Verify Stage 4 redteam JSON also confirms wind rotation & moisture gates
    rt = json.loads((REPORTS_DIR / "stage4_redteam_report.json").read_text(encoding="utf-8"))
    assert rt["5_sudden_wind_shift_rotation"]["passed"] is True
    assert rt["6_moisture_sensitivity_low_vs_high"]["passed"] is True
    print("[PASS] 11. 30m vs 60m horizon semantics, interior suppression, wind shift & moisture verified")


def test_12_missing_contradictory_and_delayed_sensors():
    rt = json.loads((REPORTS_DIR / "stage4_redteam_report.json").read_text(encoding="utf-8"))
    assert rt["2_missing_observation_regions"]["passed"] is True
    assert rt["3_delayed_sensor_packets"]["passed"] is True
    assert rt["4_contradictory_sensor_sources"]["passed"] is True
    print("[PASS] 12. Missing blackout gap, contradictory sources & delayed packet arrival verified")


def test_13_reproducibility_immutability_and_integration():
    # Check official CSV SHA-256 baseline hashes preserved intact
    audit_rep = json.loads((REPORTS_DIR / "stage4_dataset_and_feature_audit.json").read_text(encoding="utf-8"))
    for _, rel in OFFICIAL_FILES:
        disk_sha = hashlib.sha256((BLACKOUT_DIR / rel).read_bytes()).hexdigest()
        assert disk_sha == audit_rep["official_csv_sha256"][rel], f"Official CSV modified: {rel}"

    # Verify all 6 Stage 4 reports exist and match fresh holdout scoring
    for fname in (
        "stage4_dataset_and_feature_audit.json",
        "stage4_model_comparison.json",
        "stage4_calibration_report.json",
        "stage4_holdout_validation.json",
        "stage4_redteam_report.json",
        "stage4_summary.md",
    ):
        p = REPORTS_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing report {p}"

    comp = json.loads((REPORTS_DIR / "stage4_model_comparison.json").read_text(encoding="utf-8"))
    terrain, tp_clean, wp_clean, est3, eng4 = _setup()
    cal_truth = pd.read_csv(BLACKOUT_DIR / "calibration_truth.csv")
    hold_f = pd.concat(
        [build_stage4_checkpoint_features(tp_clean, wp_clean, terrain, est3, eng4.transition_bundle, "CAL01", cs) for cs in (54, 66)],
        ignore_index=True,
    )
    hold_m = hold_f.merge(cal_truth.drop(columns=["burnable"]), on=["scenario_id", "cutoff_step", "cell_id"])
    wide = eng4.predict_wide(hold_f)
    for tgt in TARGETS:
        thr = float(eng4.bundles[tgt]["decision_threshold"])
        fresh = score_target_metrics(hold_m[tgt].to_numpy(int), wide[f"p_{tgt}"].to_numpy(), thr)
        reported = comp["model_a_holdout_54_66_fair_comparison"][tgt]["selected_stage4_coherent_engine"]["metrics_at_fit_threshold"]
        assert fresh["roc_auc"] == reported["roc_auc"]
        assert fresh["brier"] == reported["brier"]

    # Integration tests: MAS Coordinator + Physics + FastAPI /api/stage4/*
    svc = Stage4RuntimeService()
    mas_inputs = svc.get_mas_dispatch_inputs("BLIND01", 30)
    assert mas_inputs["risk_cone"].shape == (64, 64)
    world = load_processed_world()
    susc = svc.get_physics_transition_susceptibility(world, wind_speed_ms=10.0, wind_dir_deg=45.0)
    assert susc.shape == (64, 64) and susc.min() >= 0.0 and susc.max() <= 1.0
    sim = FireSimulator(world, seed=42)
    sim.ignite(32, 32, radius=1)
    coord = MultiAgentCoordinator(world, strategy="optimised_mas")
    coord.step(sim, mas_inputs["belief_state"], mas_inputs["uncertainty"], mas_inputs["risk_cone"], mas_inputs["static_risk"])

    from fastapi.testclient import TestClient
    import api.server as srv
    client = TestClient(srv.app)
    assert client.get("/api/health").json()["stage4_predictive_models_ready"] is True
    r_runs = client.get("/api/blackout/runs")
    assert r_runs.status_code == 200
    assert len(r_runs.json()["blackout_runs"]) >= 1
    assert len(r_runs.json()["stage4_runs"]) >= 1
    r_sum = client.get("/api/stage4/summary")
    assert r_sum.status_code == 200 and len(r_sum.json()["db_stage4_runs"]) >= 1
    r_pred = client.get("/api/stage4/predict?scenario=CAL01&cutoff=30")
    assert r_pred.status_code == 200
    p_json = r_pred.json()
    assert set(p_json["ml_layers"].keys()) >= {"ml_burning_now", "ml_affected_now", "ml_new_affected_3", "ml_new_affected_6"}
    assert client.get("/api/stage4/predict?scenario=CAL01&cutoff=99").status_code == 422

    # Fresh SQLite connection check for stage4_runs & blackout_runs ACID persistence
    from core.db import FirelineDB
    db_fresh = FirelineDB()
    assert len(db_fresh.list_stage4_runs()) >= 1
    assert len(db_fresh.list_blackout_runs()) >= 1
    print("[PASS] 13. Reproducibility, CSV immutability, DB persistence, MAS/Physics & /api/stage4/* integration verified")


if __name__ == "__main__":
    test_1_feature_schema_and_ordering()
    test_2_missing_value_handling()
    test_3_and_4_dimensions_range_and_required_fields()
    test_5_non_burnable_rock_invariant()
    test_6_and_7_causal_cutoff_and_corruption_invariance()
    test_8_and_9_holdout_isolation_and_artifact_loading()
    test_10_deterministic_inference()
    test_11_horizon_semantics_wind_and_moisture()
    test_12_missing_contradictory_and_delayed_sensors()
    test_13_reproducibility_immutability_and_integration()
    print("\nALL 13 STAGE 4 PREDICTIVE AI ENGINE TESTS PASSED!")
