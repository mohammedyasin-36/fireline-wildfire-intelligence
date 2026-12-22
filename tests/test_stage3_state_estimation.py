"""Stage 3 (building our solution.txt) Sensor Fusion & Hidden State Estimation Test Suite.

Verifies:
  1. 3A strict causal packet filtering (available_step <= cutoff & event_step <= cutoff)
  2. 3B multi-source conflict detection (DRONE_A=0.85, DRONE_B=0.22, SAT_A=0.79 example)
  3. 3B empirical source reliability calibrated strictly on CAL01 fit cutoffs [18, 30, 42]
  4. 3C REDTEAM missing-coverage invariant (unobserved cell surrounded by fire != 0)
  5. 3C 4,096-cell reconstruction invariants & RF outperforming Sensor-Threshold Baseline on holdout [54, 66]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import BLACKOUT_DIR, clean_thermal_packets, load_and_clean_terrain
from state_estimation.reliability import calibrate_source_reliability, compute_cell_reliability
from state_estimation.sensor_fusion import build_checkpoint_fusion_features, filter_causal_packets
from state_estimation.state_estimator import HiddenStateEstimator, STAGE3_REPORT_PATH, run_stage3_pipeline


def test_3a_causal_filtering_and_4096_grid():
    tp_clean, _ = clean_thermal_packets()
    terrain, _ = load_and_clean_terrain()

    avail = filter_causal_packets(tp_clean, "BLIND01", cutoff_step=30)
    assert len(avail) > 0
    assert (avail["available_step"] <= 30).all()
    assert (avail["event_step"] <= 30).all()
    assert avail["val"].notna().all()

    fused = build_checkpoint_fusion_features(tp_clean, "BLIND01", cutoff_step=30, terrain=terrain)
    assert len(fused) == 4096
    required_cols = [
        "thermal_mean", "thermal_median", "thermal_max", "source_count",
        "quality_mean", "observation_age", "sensor_disagreement",
        "coverage_flag", "missing_flag", "recent_smooth_s2", "hot_density_s4",
    ]
    for c in required_cols:
        assert c in fused.columns, f"Missing Stage 3A feature {c}"
    assert ((fused["coverage_flag"] + fused["missing_flag"]) == 1).all()
    print("[PASS] 3A. Causal packet filtering & 4,096-cell Stage 3A features verified")


def test_3b_sensor_disagreement_detection_example():
    # Exact Stage 3B example from building our solution.txt:
    # Cell C1500: DRONE_A = 0.85, DRONE_B = 0.22, SAT_A = 0.79
    synth_tp = pd.DataFrame([
        {"scenario_id": "SYN", "packet_id": "P1", "source_id": "DRONE_A", "cell_id": "C1500",
         "event_step": 17, "available_step": 18, "thermal_value": 0.85, "thermal_unit": "fraction",
         "quality_hint": 0.85, "val": 0.85, "row": 1500 // 64, "col": 1500 % 64},
        {"scenario_id": "SYN", "packet_id": "P2", "source_id": "DRONE_B", "cell_id": "C1500",
         "event_step": 17, "available_step": 18, "thermal_value": 0.22, "thermal_unit": "fraction",
         "quality_hint": 0.65, "val": 0.22, "row": 1500 // 64, "col": 1500 % 64},
        {"scenario_id": "SYN", "packet_id": "P3", "source_id": "SAT_A", "cell_id": "C1500",
         "event_step": 17, "available_step": 18, "thermal_value": 0.79, "thermal_unit": "fraction",
         "quality_hint": 0.80, "val": 0.79, "row": 1500 // 64, "col": 1500 % 64},
        # Future packet (available_step=19 > 18) must be excluded!
        {"scenario_id": "SYN", "packet_id": "P4_FUT", "source_id": "GROUND_A", "cell_id": "C1500",
         "event_step": 18, "available_step": 19, "thermal_value": 0.10, "thermal_unit": "fraction",
         "quality_hint": 0.99, "val": 0.10, "row": 1500 // 64, "col": 1500 % 64},
    ])
    fused = build_checkpoint_fusion_features(synth_tp, "SYN", cutoff_step=18)
    rel = compute_cell_reliability(fused)
    row = rel.loc[rel["cell_id"] == "C1500"].iloc[0]

    assert row["source_count"] == 3
    assert np.isclose(row["thermal_median"], 0.79, atol=1e-4)
    assert np.isclose(row["thermal_range"], 0.63, atol=1e-4)
    assert row["sensor_disagreement"] > 0.25
    assert row["conflict_flag"] == 1
    assert np.isclose(row["observation_age"], 1.0)
    # Conflict penalizes reliability vs non-conflicting observation
    assert 0.05 < row["observation_reliability"] < 0.55
    print("[PASS] 3B. Multi-source conflict detection (DRONE_A=0.85, DRONE_B=0.22, SAT_A=0.79) verified")


def test_3c_redteam_missing_coverage_never_forces_zero():
    # Unobserved cell C1500 (missing_flag=1) surrounded by hot neighbors MUST NOT be forced to 0 fire!
    terrain, _ = load_and_clean_terrain()
    est = HiddenStateEstimator.load()

    r0, c0 = 1500 // 64, 1500 % 64
    rows = []
    idx = 0
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)]:
        cid = f"C{(r0 + dr) * 64 + (c0 + dc):04d}"
        idx += 1
        rows.append({
            "scenario_id": "SYN_MISS", "packet_id": f"M{idx}", "source_id": "DRONE_A",
            "cell_id": cid, "event_step": 30, "available_step": 30,
            "thermal_value": 0.90, "thermal_unit": "fraction", "quality_hint": 0.9,
            "val": 0.90, "row": r0 + dr, "col": c0 + dc,
        })
    tp_miss = pd.DataFrame(rows)
    fused = compute_cell_reliability(
        build_checkpoint_fusion_features(tp_miss, "SYN_MISS", cutoff_step=30, terrain=terrain),
        source_weights=est.source_weights,
    )
    preds = est.predict(fused)
    c1500_f = fused.loc[fused["cell_id"] == "C1500"].iloc[0]
    c1500_p = preds.loc[preds["cell_id"] == "C1500"].iloc[0]

    assert c1500_f["missing_flag"] == 1
    assert c1500_f["coverage_flag"] == 0
    assert c1500_p["est_affected_prob"] > 0.35, f"Missing cell falsely dropped to {c1500_p['est_affected_prob']}"
    assert c1500_p["est_burning_prob"] > 0.10, f"Missing cell burning falsely dropped to {c1500_p['est_burning_prob']}"
    assert c1500_p["observation_reliability"] < 0.15
    print(f"[PASS] 3C-REDTEAM. Unobserved C1500 surrounded by fire -> est_burn={c1500_p['est_burning_prob']:.3f}, est_aff={c1500_p['est_affected_prob']:.3f}")


def test_3c_end_to_end_and_baseline_superiority():
    rep = run_stage3_pipeline()
    assert STAGE3_REPORT_PATH.exists()
    assert rep["fit_cutoffs"] == [18, 30, 42]
    assert rep["holdout_cutoffs"] == [54, 66]

    comp = rep["cal01_holdout_54_66_comparison"]
    for tgt in ("burning_now", "affected_now"):
        rf = comp[tgt]["random_forest_fused"]
        thr = comp[tgt]["sensor_threshold_baseline"]
        assert rf["roc_auc"] > thr["roc_auc"] + 0.15, f"{tgt} RF did not clearly beat threshold"
        assert rf["brier"] < thr["brier"], f"{tgt} RF Brier worse than threshold"
        assert rf["log_loss"] < thr["log_loss"]

    # Specifically verify superiority on the 6,802 UNOBSERVED missing-coverage holdout cells
    miss = comp["missing_coverage_cells_only_redteam"]
    assert miss["burning_now_rf"]["roc_auc"] > 0.78
    assert miss["affected_now_rf"]["roc_auc"] > 0.88

    # Verify rock invariant on loaded estimator predictions for BLIND01
    terrain, _ = load_and_clean_terrain()
    tp_clean, _ = clean_thermal_packets()
    est = HiddenStateEstimator.load()
    bf = compute_cell_reliability(
        build_checkpoint_fusion_features(tp_clean, "BLIND01", cutoff_step=30, terrain=terrain),
        source_weights=est.source_weights,
    )
    bp = est.predict(bf)
    assert len(bp) == 4096
    rocks = (terrain["land_cover"].ravel() == "rock")
    assert (bp.loc[rocks, ["est_burning_prob", "est_affected_prob"]].to_numpy() == 0.0).all()
    print("[PASS] 3C. Stage 3 RF strictly beats Threshold Baseline on CAL01 holdout [54,66] & BLIND01 invariants hold")


if __name__ == "__main__":
    test_3a_causal_filtering_and_4096_grid()
    test_3b_sensor_disagreement_detection_example()
    test_3c_end_to_end_and_baseline_superiority()
    test_3c_redteam_missing_coverage_never_forces_zero()
    print("\nALL STAGE 3 SENSOR FUSION & STATE ESTIMATION TESTS PASSED!")
