"""Independent Audit & Verification Suite for Fireline + THE BLACKOUT.

Covers:
  1. Unit tests: data cleaning, unit conversions, sentinel rejection, probability invariants
  2. Strict causality proof: perturbing future packets (available_step > cutoff) gives bit-identical outputs
  3. Agent operational constraints: slope limit, capacity depletion, cooldown enforcement
  4. Real SQLite persistence & transaction rollback across fresh connections
  5. API validation, error handling, path traversal defense, file size/ext limits, rollback on failed retrain
  6. Real optional API-key authentication boundary (401 vs 200)
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.agents import MultiAgentCoordinator
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    BLACKOUT_PRED_PATH,
    calibrate_sensor_likelihood,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
    reconstruct_causal_wind,
    run_scenario_checkpoint,
    train_transition_model,
)
from core.db import FirelineDB
from core.preprocess import load_processed_world
from core.sim import FireSimulator


def test_data_cleaning_and_invariants():
    terrain, t_audit = load_and_clean_terrain()
    assert terrain["elev"].shape == (64, 64)
    assert t_audit["clean_cells"] == 4096
    assert t_audit["duplicates_removed"] == 90
    assert t_audit["elevation_ft_converted"] == 186
    assert t_audit["fuel_sentinels_cleaned"] == 71
    assert np.isfinite(terrain["elev"]).all()
    assert np.isfinite(terrain["fuel"]).all()
    assert (terrain["fuel"] >= 0).all() and (terrain["fuel"] <= 1.5).all()
    assert t_audit["non_burnable_rock_cells"] == 206

    wp, w_audit = clean_weather_packets()
    assert w_audit["duplicates_removed"] == 171
    assert w_audit["kmh_converted_to_ms"] > 1000
    assert w_audit["invalid_wind_dir_rejected"] >= 194
    valid_dirs = wp["wind_from_deg"].dropna()
    assert (valid_dirs >= 0).all() and (valid_dirs <= 360).all()
    valid_spds = wp["speed_ms"].dropna()
    assert (valid_spds >= 0).all() and (valid_spds <= 35).all()

    tp, th_audit = clean_thermal_packets()
    assert th_audit["duplicates_removed"] == 1354
    assert th_audit["pct_converted_to_fraction"] > 20000
    valid_vals = tp["val"].dropna()
    assert (valid_vals >= 0).all() and (valid_vals <= 1.2).all()
    print("[PASS] 1. Official data cleaning & physical bounds verified")


def test_strict_causality_no_future_leakage():
    terrain, _ = load_and_clean_terrain()
    model, _ = train_transition_model()
    wp, _ = clean_weather_packets()
    tp, _ = clean_thermal_packets()
    cal_truth = pd.read_csv(BLACKOUT_DIR / "calibration_truth.csv")
    sensor_stats = calibrate_sensor_likelihood(tp, cal_truth)

    cutoff = 30
    wp_orig = wp[wp["scenario_id"] == "BLIND01"].copy()
    tp_orig = tp[tp["scenario_id"] == "BLIND01"].copy()

    # Corrupt EVERY packet arriving strictly AFTER cutoff_step
    wp_corrupt = wp_orig.copy()
    fut_w = wp_corrupt["available_step"] > cutoff
    assert fut_w.sum() > 0
    wp_corrupt.loc[fut_w, "speed_ms"] = 34.0
    wp_corrupt.loc[fut_w, "wind_from_deg"] = 123.0

    tp_corrupt = tp_orig.copy()
    fut_t = tp_corrupt["available_step"] > cutoff
    assert fut_t.sum() > 0
    tp_corrupt.loc[fut_t, "val"] = 0.99

    w1 = reconstruct_causal_wind(wp_orig, cutoff, cutoff + 7)
    w2 = reconstruct_causal_wind(wp_corrupt, cutoff, cutoff + 7)
    assert w1 == w2, "FUTURE LEAKAGE in wind reconstruction!"

    r1 = run_scenario_checkpoint(terrain, model, w1, tp_orig, sensor_stats, cutoff_step=cutoff, n_ensemble=10, seed=7)
    r2 = run_scenario_checkpoint(terrain, model, w2, tp_corrupt, sensor_stats, cutoff_step=cutoff, n_ensemble=10, seed=7)
    for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
        assert np.array_equal(r1[k], r2[k]), f"FUTURE LEAKAGE detected in {k}!"
    print("[PASS] 2. Strict causality proof: bit-identical outputs when future packets corrupted")


def test_blind_csv_contract_and_invariants():
    assert BLACKOUT_PRED_PATH.exists()
    df = pd.read_csv(BLACKOUT_PRED_PATH)
    expected = ["scenario_id", "cutoff_step", "cell_id", "p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"]
    assert list(df.columns) == expected
    assert len(df) == 40960
    assert df.isna().sum().sum() == 0
    assert set(df["scenario_id"].unique()) == {"BLIND01", "BLIND02"}
    assert sorted(df["cutoff_step"].unique().tolist()) == [18, 30, 42, 54, 66]
    assert (df["p_new_affected_6"] >= df["p_new_affected_3"] - 1e-6).all()
    assert (df["p_affected_now"] >= df["p_burning_now"] - 1e-6).all()
    t = pd.read_csv(BLACKOUT_DIR / "core_reference" / "terrain.csv").drop_duplicates("cell_id")
    rocks = set(t[t["land_cover"] == "rock"]["cell_id"])
    assert (df[df["cell_id"].isin(rocks)][expected[3:]].values == 0.0).all()
    print("[PASS] 3. Blind submission CSV contract & physical invariants verified (40,960 rows)")


def test_sqlite_persistence_and_rollback():
    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "test_fireline.db"
        db1 = FirelineDB(db_path=db_file)
        rec = {
            "id": "u_test_1",
            "name": "test_run",
            "status": "completed",
            "date": "2026-12-21",
            "date_tag": "12-21-2026_1200",
            "wind_layer_name": "wind_vectors_test",
            "hotspots": [{"r": 10, "c": 10}],
            "metrics": {"total_area_ha": 42.5},
            "overlays": {"emberspread": [[0.1]]},
        }
        db1.save_ember_run(rec, origin_tag="user_run")
        db1.log_audit("test_op", "/test", "ok", "created u_test_1")

        # Verify invalid origin_tag (including deprecated seed_demo) raises & rolls back
        for bad_tag in ("fake_origin", "seed_demo"):
            try:
                db1.save_ember_run({**rec, "id": f"u_{bad_tag}"}, origin_tag=bad_tag)
                raise AssertionError(f"Expected ValueError for invalid origin_tag={bad_tag}")
            except ValueError:
                pass

        # Open a brand-new connection/instance to prove real disk persistence
        db2 = FirelineDB(db_path=db_file)
        assert db2.count_ember_runs() == 1
        loaded = db2.get_ember_run("u_test_1")
        assert loaded is not None and loaded["origin_tag"] == "user_run"
        assert loaded["metrics"]["total_area_ha"] == 42.5
        assert len(db2.list_audit_log()) == 1
        assert db2.delete_ember_run("u_test_1") is True
        assert db2.delete_ember_run("u_test_1") is False
        assert db2.count_ember_runs() == 0
    print("[PASS] 4. SQLite ACID persistence, rollback & delete verified across connections")


def test_agent_operational_constraints():
    world = load_processed_world()
    sim = FireSimulator(world, seed=42)
    sim.ignite(32, 32, radius=1)
    coord = MultiAgentCoordinator(world, strategy="optimised_mas")
    crews = [a for a in coord.agents if a.role == "crew"]
    tankers = [a for a in coord.agents if a.role == "tanker"]
    assert all(c.max_slope_deg <= 38.0 for c in crews)
    # Run 20 ticks and verify crews respect slope & cooldowns are non-negative
    for _ in range(20):
        cone = sim.predict_future_cone(horizon_ticks=4, runs=3)
        coord.step(sim, sim.state, np.zeros_like(sim.state, dtype=np.float32), cone, np.zeros_like(sim.state, dtype=np.float32))
        sim.step()
        for c in crews:
            assert world["slope"][c.r, c.c] <= c.max_slope_deg + 1e-3 or (c.r, c.c) == (c.base_r, c.base_c)
        for a in coord.agents:
            assert a.capacity >= 0.0 and a.cooldown_remaining >= 0
    assert any(a.distance_km > 0 for a in coord.agents)
    print("[PASS] 5. Agent slope, capacity, and cooldown constraints verified")


def test_api_security_validation_and_auth():
    from fastapi.testclient import TestClient
    import api.server as srv

    orig_db = srv.engine.db
    with tempfile.TemporaryDirectory() as tmp_api_db:
        srv.engine.db = FirelineDB(db_path=Path(tmp_api_db) / "test_api_fireline.db")
        try:
            client = TestClient(srv.app)

            # Health check discloses real origins, zero seed_demo rows & auth mode
            h = client.get("/api/health").json()
            assert h["database"]["db_ok"] is True
            assert h["database"]["ember_runs_seed_demo"] == 0
            assert h["ml_model_loaded"] is True
            assert "offline_physics_simulation" in h["viirs_integration"]
            assert h["auth_mode"] == "disabled_local_offline_mode"

            # Negative validation tests
            assert client.post("/api/intervene", json={"action": "nuke_everything", "r": 10, "c": 10}).status_code == 422
            assert client.post("/api/intervene", json={"action": "firebreak", "r": 99, "c": 10}).status_code == 422
            assert client.post("/api/control", json={"strategy": "magic_ai"}).status_code == 422
            assert client.get("/api/blackout/state?scenario=FAKE&cutoff=30").status_code == 422
            assert client.get("/api/blackout/state?scenario=BLIND01&cutoff=99").status_code == 422
            assert client.get("/api/ember/runs/does_not_exist").status_code == 404
            assert client.delete("/api/ember/runs/does_not_exist").status_code == 404

            # Hotspot out-of-bounds validation
            assert client.post("/api/ember/analyze", json={"hotspots": [{"r": 200, "c": 5}]}).status_code == 422

            # Path traversal defense on upload_dataset
            r_trav = client.post("/api/upload_dataset", files={"file": ("../../evil.csv", b"a,b\n1,2\n", "text/csv")})
            assert r_trav.status_code == 400, r_trav.text

            # Disallowed extension defense
            r_ext = client.post("/api/upload_dataset", files={"file": ("malware.exe", b"MZ", "application/octet-stream")})
            assert r_ext.status_code == 400, r_ext.text

            # Empty upload defense
            r_empty = client.post("/api/upload_dataset", files={"file": ("empty.csv", b"", "text/csv")})
            assert r_empty.status_code == 400, r_empty.text

            # Oversized upload defense (>10 MB)
            r_big = client.post("/api/upload_dataset", files={"file": ("big.csv", b"x" * (10 * 1024 * 1024 + 5), "text/csv")})
            assert r_big.status_code == 413, r_big.text

            # Failed retrain rollback check (bad CSV content preserves previous model_metadata.json)
            meta_path = config.MODELS_DIR / "model_metadata.json"
            before_meta = meta_path.read_text(encoding="utf-8")
            r_bad_csv = client.post("/api/upload_dataset", files={"file": ("bad.csv", b"only_text_col\nfoo\nbar\n", "text/csv")})
            assert r_bad_csv.status_code == 400
            assert meta_path.read_text(encoding="utf-8") == before_meta

            # Real VIIRS honesty check
            v = client.post("/api/ember/viirs", json={"date": "2026-12-21", "count": 3}).json()
            assert v["is_live_satellite"] is False

            # Real API-key auth enforcement when FIRELINE_API_KEY env var is set
            os.environ["FIRELINE_API_KEY"] = "audit-secret-key-123"
            try:
                assert client.delete("/api/ember/runs/does_not_exist").status_code == 401
                assert client.post("/api/ember/viirs", json={"date": "2026-12-21", "count": 3}).status_code == 401
                assert client.get("/api/stage7/run?scenario=BLIND01&policy=none&max_ticks=24").status_code == 401
                assert client.delete("/api/ember/runs/does_not_exist", headers={"X-API-Key": "wrong"}).status_code == 401
                assert client.delete("/api/ember/runs/does_not_exist", headers={"X-API-Key": "audit-secret-key-123"}).status_code == 404
                assert client.get("/api/health").json()["auth_mode"] == "api_key_enforced"
            finally:
                del os.environ["FIRELINE_API_KEY"]

            # Real end-to-end Ember create -> fetch -> delete in isolated SQLite test DB
            created = client.post("/api/ember/analyze", json={"name": "audit_e2e", "date": "2026-12-21", "runs": 3, "horizon_ticks": 6})
            assert created.status_code == 200, created.text
            cid = created.json()["id"]
            assert created.json()["origin_tag"] == "user_run"
            fetched = client.get(f"/api/ember/runs/{cid}").json()
            assert fetched["id"] == cid
            assert client.delete(f"/api/ember/runs/{cid}").status_code == 200
            assert client.get(f"/api/ember/runs/{cid}").status_code == 404
            print("[PASS] 6. API validation, security, path-traversal, rollback, auth & isolated DB CRUD verified")
        finally:
            srv.engine.db = orig_db


if __name__ == "__main__":
    test_data_cleaning_and_invariants()
    test_strict_causality_no_future_leakage()
    test_blind_csv_contract_and_invariants()
    test_sqlite_persistence_and_rollback()
    test_agent_operational_constraints()
    test_api_security_validation_and_auth()
    print("\nALL 6 INDEPENDENT AUDIT & SECURITY SUITES PASSED!")
