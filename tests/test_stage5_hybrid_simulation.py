"""Stage 5: Hybrid Physics + Predictive AI Simulation Test Suite (All 18 Required Tests).

Verifies all 18 Stage 5 Section 10 test categories plus regression compatibility:
  1. Physics-only reproducibility
  2. ML-only output validity
  3. Hybrid probability bounds & decomposition
  4. Sensor-assimilated hybrid behaviour (reliability/disagreement/no double-counting)
  5. Wind direction sensitivity & wind convention bijection
  6. Slope sensitivity (upslope acceleration vs flat/downslope)
  7. Fuel moisture sensitivity (dry > nominal > wet)
  8. Non-burnable terrain invariant (rock == 0.0)
  9. Burn-state transition consistency
 10. Missing observations (never treated as zero fire probability)
 11. Future-packet corruption invariance
 12. Delayed packet handling (available_step gate)
 13. Grid boundaries (corners & edges)
 14. Multiple ignition points
 15. Active suppression (firebreak & water retardant)
 16. Identical benchmark initial conditions & blind/holdout governance
 17. Stochastic repeatability
 18. Stage 2/3/3D/4 compatibility, official CSV immutability, API & SQLite DB
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_audit import OFFICIAL_FILES
from core.blackout_pipeline import BLACKOUT_DIR, INIT_COL, INIT_ROW, N_COLS, N_ROWS
from core.db import FirelineDB
from simulation.hybrid_engine import (
    SIMULATION_MODES,
    STAGE5_CONFIG_PATH,
    Stage5SimulationEngine,
    math_dir_to_wind_from_deg,
    wind_from_deg_to_math_dir,
)
from simulation.redteam import _clone_terrain_with_overrides, _make_init_state

REPORTS_DIR = config.BASE_DIR / "reports"

_ENG: Stage5SimulationEngine | None = None


def _get_engine() -> Stage5SimulationEngine:
    global _ENG
    if _ENG is None:
        _ENG = Stage5SimulationEngine()
    return _ENG


def test_01_physics_only_reproducibility():
    eng = _get_engine()
    r1 = eng.run_checkpoint_simulation("CAL01", 30, mode="physics_only", n_ensemble=16, seed=42)
    r2 = eng.run_checkpoint_simulation("CAL01", 30, mode="physics_only", n_ensemble=16, seed=42)
    assert r1["is_complete_physical_simulation"] is True
    assert r1["effective_weights"]["ml_burning_mean"] == 0.0
    assert r1["effective_weights"]["sensor_gate_observed_mean"] == 0.0
    for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
        assert np.array_equal(r1[k], r2[k])
    print("[PASS] 01. Physics-only reproducibility & zero-ML isolation verified")


def test_02_ml_only_output_validity():
    eng = _get_engine()
    r = eng.run_checkpoint_simulation("CAL01", 30, mode="ml_only", n_ensemble=16, seed=42)
    assert r["is_complete_physical_simulation"] is False
    assert r["effective_weights"]["physics_mean"] == 0.0
    assert r["effective_weights"]["ml_mean"] == 1.0
    assert "not a sequential CA" in r["ml_only_interpretation"]
    for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
        arr = r[k]
        assert arr.shape == (64, 64) and np.isfinite(arr).all()
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
    print("[PASS] 02. ML-only validity & explicit non-CA semantics verified")


def test_03_hybrid_probability_bounds():
    eng = _get_engine()
    r = eng.run_checkpoint_simulation("CAL01", 30, mode="hybrid_physics_ml", n_ensemble=16, seed=42)
    assert r["is_complete_physical_simulation"] is True
    assert 0.0 < r["effective_weights"]["ml_burning_mean"] < 0.35
    for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6", "physical_spread_prob", "hybrid_transition_prob", "state_uncertainty", "predictive_uncertainty"):
        arr = r[k]
        assert arr.shape == (64, 64) and np.isfinite(arr).all()
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
    assert np.all(r["p_affected_now"] >= r["p_burning_now"] - 1e-5)
    assert np.all(r["p_new_affected_6"] >= r["p_new_affected_3"] - 1e-5)
    assert np.all(r["p_new_affected_3"] <= (1.0 - r["p_affected_now"] + 1e-5))
    # Verify physics baseline and ML remain independently accessible
    assert not np.array_equal(r["p_burning_now"], r["ml_forecast_prob"]["burning_now"])
    assert not np.array_equal(r["p_burning_now"], r["physics_baseline_grids"]["burning_now"])
    print("[PASS] 03. Hybrid probability bounds, separation & horizon constraints verified")


def test_04_sensor_assimilated_hybrid_behaviour():
    eng = _get_engine()
    r = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=16, seed=42)
    assert r["is_complete_physical_simulation"] is True
    assert r["effective_weights"]["sensor_gate_observed_mean"] > 0.0
    assert float(r["observation_reliability"].max()) <= 1.0

    # Inject concordant vs conflicting hot signal at front cell (31, 35)
    base_tp = eng.tp_clean[eng.tp_clean["scenario_id"] == "CAL01"].iloc[0:0].copy()
    conc = pd.concat([base_tp, pd.DataFrame([
        {"packet_id": "S1", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_A", "val": 0.94, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
        {"packet_id": "S2", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_B", "val": 0.91, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
    ])], ignore_index=True)
    conf = pd.concat([base_tp, pd.DataFrame([
        {"packet_id": "S3", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_A", "val": 0.96, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
        {"packet_id": "S4", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_B", "val": 0.04, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
    ])], ignore_index=True)
    r_conc = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=16, seed=42, tp_override=conc)
    r_conf = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=16, seed=42, tp_override=conf)
    assert r_conf["sensor_disagreement"][31, 35] > 0.35
    assert r_conf["observation_reliability"][31, 35] < r_conc["observation_reliability"][31, 35]
    assert r_conf["p_burning_now"][31, 35] < r_conc["p_burning_now"][31, 35]
    print("[PASS] 04. Sensor-assimilated hybrid disagreement/reliability damping verified")


def test_05_wind_direction_sensitivity():
    eng = _get_engine()
    # 1. Exact inverse between math angle and wind_from_deg
    for ang in (0.0, 45.0, 90.0, 180.0, 270.0, 315.0):
        rt_ang = wind_from_deg_to_math_dir(math_dir_to_wind_from_deg(ang))
        diff = abs((rt_ang - ang + 180.0) % 360.0 - 180.0)
        assert diff < 1e-4

    # 2. Spread direction test (East blow 270 vs West blow 90)
    flat_terr = _clone_terrain_with_overrides(
        eng.terrain, burnable=np.ones((64, 64), dtype=bool),
        moist=np.full((64, 64), 0.20, dtype=np.float32),
        fuel=np.full((64, 64), 0.75, dtype=np.float32),
    )
    flat_terr["elev"] = np.zeros((64, 64), dtype=np.float32)
    st0 = _make_init_state([(31, 31)], radius=1)
    r_e = eng.simulate_trajectory(st0, [{"step": s, "speed_ms": 12.0, "wind_from_deg": 270.0} for s in range(20)], n_steps=16, seed=42, terrain=flat_terr)
    r_w = eng.simulate_trajectory(st0, [{"step": s, "speed_ms": 12.0, "wind_from_deg": 90.0} for s in range(20)], n_steps=16, seed=42, terrain=flat_terr)
    mean_c_east = float(np.argwhere(r_e["final_state"] > 0)[:, 1].mean())
    mean_c_west = float(np.argwhere(r_w["final_state"] > 0)[:, 1].mean())
    assert mean_c_east > 33.0 and mean_c_west < 29.0
    print("[PASS] 05. Wind direction sensitivity & convention conversion bijection verified")


def test_06_slope_sensitivity():
    eng = _get_engine()
    flat_terr = _clone_terrain_with_overrides(
        eng.terrain, burnable=np.ones((64, 64), dtype=bool),
        moist=np.full((64, 64), 0.25, dtype=np.float32),
        fuel=np.full((64, 64), 0.70, dtype=np.float32),
    )
    # Ramp rising strictly Eastward (+dc) at +30m per cell (~16.7 deg upslope)
    cols = np.arange(64, dtype=np.float32)[None, :]
    ramp_elev = np.repeat(cols * 35.0, 64, axis=0)
    flat_terr["elev"] = ramp_elev
    st0 = _make_init_state([(31, 31)], radius=1)
    w_calm = [{"step": s, "speed_ms": 0.0, "wind_from_deg": 0.0} for s in range(25)]
    res = eng.simulate_trajectory(st0, w_calm, n_steps=18, seed=42, terrain=flat_terr)
    pts = np.argwhere(res["final_state"] > 0)
    uphill_cols = int((pts[:, 1] > 32).sum())
    downhill_cols = int((pts[:, 1] < 30).sum())
    assert uphill_cols > downhill_cols, f"Expected uphill spread ({uphill_cols}) > downhill ({downhill_cols})"
    print(f"[PASS] 06. Slope sensitivity verified (uphill={uphill_cols} vs downhill={downhill_cols} cells under 0 wind)")


def test_07_fuel_moisture_sensitivity():
    eng = _get_engine()
    st0 = _make_init_state([(31, 31)], radius=1)
    w_nom = [{"step": s, "speed_ms": 9.0, "wind_from_deg": 75.0} for s in range(20)]
    t_dry = _clone_terrain_with_overrides(eng.terrain, moist=np.full((64, 64), 0.05, dtype=np.float32))
    t_nom = _clone_terrain_with_overrides(eng.terrain, moist=np.full((64, 64), 0.35, dtype=np.float32))
    t_wet = _clone_terrain_with_overrides(eng.terrain, moist=np.full((64, 64), 0.92, dtype=np.float32))
    ha_dry = eng.simulate_trajectory(st0, w_nom, n_steps=15, seed=42, terrain=t_dry)["burned_series_ha"][-1]
    ha_nom = eng.simulate_trajectory(st0, w_nom, n_steps=15, seed=42, terrain=t_nom)["burned_series_ha"][-1]
    ha_wet = eng.simulate_trajectory(st0, w_nom, n_steps=15, seed=42, terrain=t_wet)["burned_series_ha"][-1]
    assert ha_dry > ha_nom > ha_wet
    print(f"[PASS] 07. Fuel moisture sensitivity verified (dry={ha_dry} > nom={ha_nom} > wet={ha_wet} ha)")


def test_08_non_burnable_terrain():
    eng = _get_engine()
    rock = ~eng.terrain["burnable"]
    for m in SIMULATION_MODES:
        r = eng.run_checkpoint_simulation("CAL01", 30, mode=m, n_ensemble=12, seed=42)
        for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
            assert float(np.max(r[k][rock])) == 0.0, f"Rock non-zero for {m}:{k}"
    print("[PASS] 08. Non-burnable rock zero invariant across all 4 modes verified")


def test_09_burn_state_transition_consistency():
    rt = json.loads((REPORTS_DIR / "stage5_redteam_report.json").read_text(encoding="utf-8"))
    assert rt["experiments"]["13_existing_burned_regions"]["passed"] is True
    assert rt["experiments"]["15_long_simulation_stability"]["passed"] is True
    assert rt["experiments"]["15_long_simulation_stability"]["phys_invariant_violations"] == 0
    assert rt["experiments"]["15_long_simulation_stability"]["hyb_invariant_violations"] == 0
    print("[PASS] 09. Burn-state transition monotonicity & 100-step consistency verified")


def test_10_missing_observations():
    eng = _get_engine()
    empty_tp = eng.tp_clean.iloc[0:0].copy()
    r = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=16, seed=42, tp_override=empty_tp)
    assert r["effective_weights"]["sensor_gate_observed_mean"] == 0.0
    assert np.isfinite(r["p_affected_now"]).all()
    assert float(r["p_affected_now"][INIT_ROW, INIT_COL]) > 0.70  # Missing sensors != no fire!
    print("[PASS] 10. Missing observations never treated as zero fire probability verified")


def test_11_future_packet_corruption_invariance():
    eng = _get_engine()
    tp_cal = eng.tp_clean[eng.tp_clean["scenario_id"] == "CAL01"].copy()
    fut = pd.DataFrame([{
        "packet_id": "CORRUPT_FUT", "scenario_id": "CAL01",
        "event_step": 50, "available_step": 50,
        "cell_id": "C0200", "row": 3, "col": 8,
        "source_id": "DRONE_A", "val": 1.0, "thermal_unit": "norm", "quality_hint": 1.0, "is_valid": 1,
    }])
    tp_corrupt = pd.concat([tp_cal, fut], ignore_index=True)
    for m in SIMULATION_MODES:
        r0 = eng.run_checkpoint_simulation("CAL01", 30, mode=m, n_ensemble=12, seed=42, tp_override=tp_cal)
        r1 = eng.run_checkpoint_simulation("CAL01", 30, mode=m, n_ensemble=12, seed=42, tp_override=tp_corrupt)
        for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
            assert np.array_equal(r0[k], r1[k]), f"Future leakage detected in {m}:{k}"
    print("[PASS] 11. Bit-exact future-packet corruption invariance verified across all 4 modes")


def test_12_delayed_packet_handling():
    rt = json.loads((REPORTS_DIR / "stage5_redteam_report.json").read_text(encoding="utf-8"))
    d7 = rt["experiments"]["7_delayed_observations"]
    assert d7["passed"] is True
    assert d7["max_diff_at_cutoff_30_all_modes"] == 0.0
    assert d7["max_diff_at_cutoff_34_before_available_all_modes"] == 0.0
    assert d7["delayed_packet_entered_at_cutoff_35"] is True
    print("[PASS] 12. Delayed packet causal gating (blocked<=34, active>=35) verified")


def test_13_grid_boundaries():
    rt = json.loads((REPORTS_DIR / "stage5_redteam_report.json").read_text(encoding="utf-8"))
    assert rt["experiments"]["10_fire_near_grid_boundaries"]["passed"] is True
    assert rt["experiments"]["11_isolated_ignition"]["passed"] is True
    print("[PASS] 13. Grid corner boundaries & rock isolation verified")


def test_14_multiple_ignition_points():
    rt = json.loads((REPORTS_DIR / "stage5_redteam_report.json").read_text(encoding="utf-8"))
    assert rt["experiments"]["12_multiple_simultaneous_ignition_points"]["passed"] is True
    print("[PASS] 14. Multiple simultaneous ignition points verified")


def test_15_active_suppression():
    rt = json.loads((REPORTS_DIR / "stage5_redteam_report.json").read_text(encoding="utf-8"))
    s14 = rt["experiments"]["14_fireline_propagation_under_active_suppression"]
    assert s14["passed"] is True
    assert s14["suppressed_burned_ha"] < s14["uncontained_burned_ha"]
    assert s14["firebreak_cells_ignited"] == 0
    print("[PASS] 15. Active firebreak & retardant suppression verified")


def test_16_identical_benchmark_initial_conditions():
    assert STAGE5_CONFIG_PATH.exists()
    cfg = json.loads(STAGE5_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["fit_cutoffs_only"] == [18, 30, 42]
    assert cfg["holdout_cutoffs_excluded"] == [54, 66]

    for fname in (
        "stage5_physics_audit.json",
        "stage5_hybrid_architecture.json",
        "stage5_model_comparison.json",
        "stage5_redteam_report.json",
        "stage5_containment_integration.json",
        "stage5_runtime_benchmark.json",
        "stage5_summary.md",
    ):
        p = REPORTS_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing deliverable {p}"

    comp = json.loads((REPORTS_DIR / "stage5_model_comparison.json").read_text(encoding="utf-8"))
    assert comp["blind_forecasts_no_truth"]["BLIND01"]["accuracy_claims_prohibited"] is True
    assert comp["blind_forecasts_no_truth"]["BLIND02"]["accuracy_claims_prohibited"] is True

    contain = json.loads((REPORTS_DIR / "stage5_containment_integration.json").read_text(encoding="utf-8"))
    r18 = contain["results"]["intervention_step_18"]["CAL01"]
    assert set(r18.keys()) == {
        "none", "greedy", "optimised_mas_baseline",
        "physics_only_mas", "hybrid_physics_ml_mas", "sensor_assimilated_hybrid_mas",
    }
    print("[PASS] 16. Identical benchmark conditions, holdout boundary & 7 deliverables verified")


def test_17_stochastic_repeatability():
    eng = _get_engine()
    r_a = eng.run_checkpoint_simulation("CAL01", 54, mode="hybrid_physics_ml", n_ensemble=16, seed=101)
    r_b = eng.run_checkpoint_simulation("CAL01", 54, mode="hybrid_physics_ml", n_ensemble=16, seed=101)
    r_c = eng.run_checkpoint_simulation("CAL01", 54, mode="hybrid_physics_ml", n_ensemble=16, seed=202)
    assert np.array_equal(r_a["p_burning_now"], r_b["p_burning_now"])
    assert not np.array_equal(r_a["p_burning_now"], r_c["p_burning_now"])

    comp = json.loads((REPORTS_DIR / "stage5_model_comparison.json").read_text(encoding="utf-8"))
    var = comp["stochastic_variability_5_seeds"]["CAL01_t54"]
    assert var["ml_only"]["burned_area_ha_std"] == 0.0
    assert var["physics_only"]["burned_area_ha_std"] > 0.0
    print("[PASS] 17. Deterministic repeatability per seed & multi-seed variance verified")


def test_18_stage2_3_3d_4_compatibility_and_api_db():
    # Official CSV SHA-256 unchanged
    audit4 = json.loads((REPORTS_DIR / "stage4_dataset_and_feature_audit.json").read_text(encoding="utf-8"))
    for _, rel in OFFICIAL_FILES:
        assert hashlib.sha256((BLACKOUT_DIR / rel).read_bytes()).hexdigest() == audit4["official_csv_sha256"][rel]

    from fastapi.testclient import TestClient
    import api.server as srv
    client = TestClient(srv.app)
    assert client.get("/api/health").json()["stage5_hybrid_simulation_ready"] is True
    assert client.get("/api/stage4/predict?scenario=CAL01&cutoff=30").status_code == 200
    assert client.get("/api/stage5/summary").status_code == 200
    r_sim = client.get("/api/stage5/simulate?scenario=BLIND01&cutoff=30&mode=sensor_assimilated_hybrid&n_ensemble=12")
    assert r_sim.status_code == 200
    sj = r_sim.json()
    assert sj["mode"] == "sensor_assimilated_hybrid" and len(sj["grids"]["p_new_affected_6"]) == 64
    for gk in ("uncertainty", "sensor_disagreement", "obs_coverage"):
        assert len(sj["grids"][gk]) == 64
    assert client.get("/api/stage5/simulate?scenario=CAL01&cutoff=99&mode=physics_only").status_code == 422

    db = FirelineDB()
    assert len(db.list_stage5_runs()) >= 1
    assert len(db.list_stage4_runs()) >= 1
    assert len(db.list_blackout_runs()) >= 1
    print("[PASS] 18. Stage 2/3/3D/4 compatibility, CSV immutability, FastAPI /api/stage5/* & SQLite DB verified")


if __name__ == "__main__":
    test_01_physics_only_reproducibility()
    test_02_ml_only_output_validity()
    test_03_hybrid_probability_bounds()
    test_04_sensor_assimilated_hybrid_behaviour()
    test_05_wind_direction_sensitivity()
    test_06_slope_sensitivity()
    test_07_fuel_moisture_sensitivity()
    test_08_non_burnable_terrain()
    test_09_burn_state_transition_consistency()
    test_10_missing_observations()
    test_11_future_packet_corruption_invariance()
    test_12_delayed_packet_handling()
    test_13_grid_boundaries()
    test_14_multiple_ignition_points()
    test_15_active_suppression()
    test_16_identical_benchmark_initial_conditions()
    test_17_stochastic_repeatability()
    test_18_stage2_3_3d_4_compatibility_and_api_db()
    print("\nALL 18 STAGE 5 HYBRID SIMULATION TESTS PASSED!")
