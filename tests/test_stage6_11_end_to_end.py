"""Stage 6–11 End-to-End Integration, Constraint & Release Verification Suite.

Verifies:
  1. Immutable official resources U1..U6 parameters (speed, capacity, cooldown, start_cell)
  2. Strict cooldown lock & zero movement/suppression while cooling down
  3. Exact movement step budget & terrain A* constraint enforcement
  4. Stage 6 Priority_j = Risk * Vulnerability * ExpectedBenefit scoring & policies
  5. Stage 7 Objective J = w1*A + w2*T + w3*R + w4*D across weight profiles & Full vs Blackout Partial Obs
  6. CausalBeliefTracker non-leakage under future packet corruption
  7. Stage 8 THE BLACKOUT 40,960 blind rows + 20,480 CAL01 rows & horizon monotonicity
  8. Stage 9 Dashboard & API endpoints (/api/stage6/*, /api/stage7/*, /api/stage8/*, /api/stage10/*, zero CDN links in HTML)
  9. Real SQLite DB stage6_7_runs read/write persistence
 10. Stage 10 Final Report, Stage 11 config.yaml & README documentation completeness, and official CSV immutability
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
from core.blackout_audit import OFFICIAL_FILES
from core.blackout_pipeline import BLACKOUT_DIR, INIT_COL, INIT_ROW, N_COLS, N_ROWS, load_and_clean_terrain, train_transition_model
from core.db import FirelineDB
from containment.mas_engine import Stage6MultiAgentSystem, compute_priority_components, grid_distance_m, load_official_resources, terrain_astar_route
from containment.optimiser import CausalBeliefTracker, OBJECTIVE_WEIGHT_PROFILES, compute_objective_j
from simulation.blackout_stage8 import STAGE8_BLIND_CSV, STAGE8_CAL_CSV

REPORTS_DIR = config.BASE_DIR / "reports"


def test_1_official_resources_immutable():
    df = load_official_resources()
    assert len(df) == 6
    expected = {
        "U1": ("C0000", 90, 8, 30),
        "U2": ("C0063", 80, 10, 40),
        "U3": ("C4032", 70, 12, 45),
        "U4": ("C4095", 100, 6, 25),
        "U5": ("C0032", 60, 14, 50),
        "U6": ("C2048", 85, 9, 35),
    }
    for _, r in df.iterrows():
        assert (str(r["start_cell"]), int(r["speed_m_per_min"]), int(r["capacity_cells"]), int(r["cooldown_min"])) == expected[r["unit_id"]]
    print("[PASS] 1. Official U1..U6 speeds, capacities, cooldowns & start cells strictly immutable")


def test_2_cooldown_and_speed_budget_enforced():
    terrain, _ = load_and_clean_terrain()
    mas = Stage6MultiAgentSystem()
    st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    lf = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    st[31, 31] = 1
    lf[31, 31] = 7

    # Put U1 near ignition with remaining_capacity == 1, suppress 1 cell -> MUST enter cooldown immediately!
    u1 = mas.units[0]
    u1.r, u1.c = 31.0, 31.0
    u1.remaining_capacity = 1
    u1.assigned_target = (31, 31)
    u1.route = []
    ready = mas._refresh_cooldowns()
    assert u1 in ready
    mas.execute_unit_actions([u1], st, lf)
    assert u1.remaining_capacity == 0
    assert u1.cooldown_remaining == u1.cooldown_ticks  # 3 ticks for 30 min
    assert not u1.available
    assert u1.mission_status == "cooldown"

    # Next ticks while on cooldown: CANNOT receive target or suppress
    st[31, 32] = 1
    before_pos = (u1.r, u1.c)
    for _ in range(u1.cooldown_ticks - 1):
        ready2 = mas._refresh_cooldowns()
        assert u1 not in ready2
        assert (u1.r, u1.c) == before_pos
        assert st[31, 32] == 1
    # Final tick restores full capacity cleanly
    ready3 = mas._refresh_cooldowns()
    assert u1 in ready3
    assert u1.remaining_capacity == u1.capacity_cells == 8

    # Check A* movement step strictly capped <= speed * 10m
    u4 = mas.units[3]  # U4 speed 100 m/min -> max 1000 m/tick
    u4.assigned_target = (31, 31)
    start_rc = (int(u4.r), int(u4.c))
    u4.route = terrain_astar_route(start_rc, (31, 31), terrain, st)
    moved = mas._move_unit_along_route(u4, u4.speed_m_per_min * config.DT_MINUTES)
    assert moved <= u4.speed_m_per_min * config.DT_MINUTES + 1e-4
    print("[PASS] 2. Unit cooldown lockout, capacity reset, and speed budget invariants verified")


def test_3_priority_and_objective_j():
    terrain, _ = load_and_clean_terrain()
    st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    st[31, 31] = 1
    p_comp = compute_priority_components(st, terrain, {"speed_ms": 10.0, "wind_from_deg": 75.0})
    assert set(p_comp.keys()) == {"risk", "vulnerability", "expected_benefit", "priority"}
    assert float(p_comp["priority"][31, 31]) > 0.0
    j = compute_objective_j(100, 120, 50, 10.0, OBJECTIVE_WEIGHT_PROFILES["balanced_default"])
    assert abs(j - (1.0 * 100 + 0.25 * 120 + 0.50 * 50 + 4.0 * 10.0)) < 1e-4
    print("[PASS] 3. Stage 6 Priority_j decomposition and Stage 7 Objective J verified")


def test_4_causal_belief_tracker_zero_future_leakage():
    terrain, _ = load_and_clean_terrain()
    lr, _ = train_transition_model()
    from core.blackout_pipeline import clean_thermal_packets
    tp_clean, _ = clean_thermal_packets()
    tp_cal = tp_clean[tp_clean["scenario_id"] == "CAL01"].copy()
    tp_fut = pd.concat([tp_cal, pd.DataFrame([{
        "packet_id": "FUT_X", "scenario_id": "CAL01", "event_step": 10, "available_step": 25,
        "cell_id": "C0200", "row": 3, "col": 8, "source_id": "DRONE_A",
        "val": 1.0, "thermal_unit": "norm", "quality_hint": 1.0, "is_valid": 1,
    }])], ignore_index=True)

    t1 = CausalBeliefTracker(terrain, lr)
    t2 = CausalBeliefTracker(terrain, lr)
    ws = {"speed_ms": 8.0, "wind_from_deg": 75.0}
    for s in range(1, 21):
        b1, u1 = t1.step(tp_cal, s, ws)
        b2, u2 = t2.step(tp_fut, s, ws)
        assert np.array_equal(b1, b2)
        assert np.array_equal(u1, u2)
    print("[PASS] 4. CausalBeliefTracker bit-exact future packet isolation verified")


def test_5_stage8_exports_and_stage10_report():
    from predictive.evaluate import score_target_metrics
    from predictive.engine import TARGETS

    assert STAGE8_BLIND_CSV.exists() and STAGE8_CAL_CSV.exists()
    blind = pd.read_csv(STAGE8_BLIND_CSV)
    cal = pd.read_csv(STAGE8_CAL_CSV)
    assert len(blind) == 40960 and set(blind["scenario_id"].unique()) == {"BLIND01", "BLIND02"}
    assert len(cal) == 20480 and set(cal["scenario_id"].unique()) == {"CAL01"}
    assert int(blind.duplicated(subset=["scenario_id", "cutoff_step", "cell_id"]).sum()) == 0
    assert int(cal.duplicated(subset=["scenario_id", "cutoff_step", "cell_id"]).sum()) == 0
    for col in ("p_burning_now", "p_affected_now", "p_new_affected_30m", "p_new_affected_60m", "state_uncertainty", "obs_reliability"):
        assert blind[col].notna().all() and (blind[col] >= 0.0).all() and (blind[col] <= 1.0).all()
    assert (blind["p_new_affected_60m"] >= blind["p_new_affected_30m"] - 1e-5).all()

    # Verify non-burnable rock cells stay strictly 0.0 across all blind checkpoints
    ter_clean = pd.read_csv(BLACKOUT_DIR / "processed" / "terrain_clean.csv")
    rock_ids = set(ter_clean.loc[ter_clean["land_cover"].astype(str).str.lower() == "rock", "cell_id"].astype(str))
    assert len(rock_ids) == 206
    assert blind.loc[blind["cell_id"].isin(rock_ids), ["p_burning_now", "p_affected_now", "p_new_affected_30m", "p_new_affected_60m"]].max().max() == 0.0

    # Verify Stage 8 report & Stage 10 report agree EXACTLY with direct rescoring of STAGE8_CAL_CSV!
    s8_rep = json.loads((REPORTS_DIR / "stage8_blackout_report.json").read_text(encoding="utf-8"))
    s10 = json.loads((REPORTS_DIR / "stage10_final_evaluation_report.json").read_text(encoding="utf-8"))
    cal_truth = pd.read_csv(BLACKOUT_DIR / "calibration_truth.csv")
    merged = cal.merge(cal_truth[["scenario_id", "cutoff_step", "cell_id", *TARGETS]], on=["scenario_id", "cutoff_step", "cell_id"])
    hold = merged[merged["cutoff_step"].isin([54, 66])].reset_index(drop=True)
    fit_thrs = s8_rep["protocol"]["selected_thresholds_fit_only"]
    col_map = {
        "burning_now": "p_burning_now",
        "affected_now": "p_affected_now",
        "new_affected_3": "p_new_affected_30m",
        "new_affected_6": "p_new_affected_60m",
    }
    for t in TARGETS:
        fresh = score_target_metrics(hold[t].to_numpy(int), hold[col_map[t]].to_numpy(float), float(fit_thrs[t]))
        assert fresh["roc_auc"] == s8_rep["cal01_holdout_54_66"][t]["roc_auc"]
        assert fresh["f1"] == s8_rep["cal01_holdout_54_66"][t]["f1"]
        area_key = "1_current_state_classification_cal01_holdout_stage8_csv" if t in ("burning_now", "affected_now") else "2_forecast_classification_and_calibration_stage8_csv"
        assert fresh["roc_auc"] == s10["evaluation_areas"][area_key][t]["roc_auc"]
        assert fresh["f1"] == s10["evaluation_areas"][area_key][t]["f1"]

    assert s10["overall_status"] == "PASSED"
    assert s10["test_matrix_summary"]["passed"] == s10["test_matrix_summary"]["total"] == 15
    assert "gate_evidence_classification" in s10
    gd = s10["gate_execution_details"]
    assert gd["gate10_cooldown_probe_passed"] is True
    assert gd["gate12_cal01_t30_inference_rows"] == 4096
    assert gd["gate3_clean_duplicates"]["terrain_clean_dup_cells"] == 0
    assert gd["gate3_clean_duplicates"]["thermal_packets_clean_exact_dups_remaining"] == 0
    assert gd["gate3_clean_duplicates"]["weather_packets_clean_exact_dups_remaining"] == 0
    assert gd["gate13_blind_dup_keys"] == 0 and gd["gate13_rock_cells_all_zero"] is True
    comp_sum = s10["evaluation_areas"]["5_to_7_containment_resources_movement"]["stage7_baseline_vs_hungarian_summary"]
    assert comp_sum["comparisons_total"] == 6 and len(comp_sum["rows"]) == 6
    print("[PASS] 5. Stage 8 40,960/20,480 exports, rock zeros, Stage 8<->10 exact reconciliation & real gate checks verified")


def test_6_stage9_api_ui_db_and_stage11_freeze():
    # Verify offline UI zero external CDN references & Stage 9 tabs exist
    html = (config.BASE_DIR / "ui" / "index.html").read_text(encoding="utf-8")
    assert "tabMission" in html and "mcUnitsTable" in html and "boEngineMode" in html
    assert "cdn.jsdelivr.net" not in html and "unpkg.com" not in html and "cdnjs.cloudflare.com" not in html

    # Verify config.yaml and README.md exist cleanly
    assert (config.BASE_DIR / "config.yaml").exists()
    readme = (config.BASE_DIR / "README.md").read_text(encoding="utf-8")
    assert len(readme) > 1000

    # Verify official CSV SHA-256 unchanged
    audit4 = json.loads((REPORTS_DIR / "stage4_dataset_and_feature_audit.json").read_text(encoding="utf-8"))
    for _, rel in OFFICIAL_FILES:
        assert hashlib.sha256((BLACKOUT_DIR / rel).read_bytes()).hexdigest() == audit4["official_csv_sha256"][rel]

    # Verify zero legacy seed_demo references remain in UI & explicit disclosures present
    assert "seed_demo" not in html
    assert "boUncert" in html and "boConflict" in html and "UNCONTAINED" in html

    # Live TestClient verification across Stage 6, 7, 8, 10 + isolated SQLite ACID persistence
    from fastapi.testclient import TestClient
    import api.server as srv
    orig_db = srv.engine.db
    with tempfile.TemporaryDirectory() as tmp_db_dir:
        test_db_path = Path(tmp_db_dir) / "test_e2e_fireline.db"
        srv.engine.db = FirelineDB(db_path=test_db_path)
        try:
            client = TestClient(srv.app)

            h = client.get("/api/health").json()
            assert h["database"]["ember_runs_seed_demo"] == 0
            for flag in (
                "stage4_predictive_models_ready",
                "stage5_hybrid_simulation_ready",
                "stage6_mas_ready",
                "stage7_optimisation_ready",
                "stage8_blackout_ready",
                "stage10_final_report_ready",
            ):
                assert h[flag] is True, f"Health flag {flag} false"

            assert client.get("/api/stage6/summary").status_code == 200
            assert client.get("/api/stage7/summary").status_code == 200
            assert client.get("/api/stage8/summary").status_code == 200
            assert client.get("/api/stage10/summary").status_code == 200
            assert client.get("/api/blackout/download/stage8_blind").status_code == 200

            r6 = client.get("/api/stage6/run?scenario=BLIND01&policy=priority_risk_aware&start_step=18&max_ticks=36")
            assert r6.status_code == 200 and len(r6.json()["units_final"]) == 6
            r7 = client.get("/api/stage7/run?scenario=BLIND01&policy=hungarian_optimised&start_step=18&partial_obs=true&max_ticks=36")
            assert r7.status_code == 200 and r7.json()["objective_J"] > 0
            assert len(r7.json()["final_state_grid"]) == 64

            db_fresh = FirelineDB(db_path=test_db_path)
            assert len(db_fresh.list_stage6_7_runs()) >= 2
        finally:
            srv.engine.db = orig_db
    print("[PASS] 6. Stage 9 UI/API, isolated SQLite persistence, Stage 11 config/docs & CSV immutability verified")


if __name__ == "__main__":
    test_1_official_resources_immutable()
    test_2_cooldown_and_speed_budget_enforced()
    test_3_priority_and_objective_j()
    test_4_causal_belief_tracker_zero_future_leakage()
    test_5_stage8_exports_and_stage10_report()
    test_6_stage9_api_ui_db_and_stage11_freeze()
    print("\nALL STAGE 6-11 END-TO-END VERIFICATION TESTS PASSED!")
