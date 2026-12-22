"""Stage 5: 15-Experiment REDTEAM Simulation & Physical Invariant Validation Suite.

Executes all 15 stress tests specified in Stage 5 Section 7 plus structural,
causality, bounds, and monotonicity invariants across all 4 simulation modes.
Outputs reports/stage5_redteam_report.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import N_COLS, N_ROWS
from simulation.hybrid_engine import SIMULATION_MODES, Stage5SimulationEngine, ca_single_step, compute_pairwise_neighbor_probs

REPORTS_DIR = config.BASE_DIR / "reports"


def _clone_terrain_with_overrides(
    base_terrain: dict,
    burnable: np.ndarray | None = None,
    moist: np.ndarray | None = None,
    fuel: np.ndarray | None = None,
) -> dict:
    terr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_terrain.items()}
    if burnable is not None:
        terr["burnable"] = burnable.astype(bool)
    if moist is not None:
        terr["moist"] = moist.astype(np.float32)
    if fuel is not None:
        terr["fuel"] = fuel.astype(np.float32)
    return terr


def _make_init_state(coords: list[tuple[int, int]], radius: int = 0) -> np.ndarray:
    st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    for r0, c0 in coords:
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < N_ROWS and 0 <= cc < N_COLS:
                    st[rr, cc] = 1
    return st


def run_stage5_redteam_suite(save: bool = True, engine: Stage5SimulationEngine | None = None) -> dict:
    """Runs all 15 Section 7 REDTEAM experiments and verifies physical/causal invariants."""
    eng = engine if engine is not None else Stage5SimulationEngine()
    burnable = eng.terrain["burnable"]
    results: dict[str, dict] = {}

    # 1. Sudden wind-direction reversal (blow East 270 -> reverse West 90 at t=15)
    flat_terr = _clone_terrain_with_overrides(eng.terrain, burnable=np.ones((N_ROWS, N_COLS), dtype=bool), moist=np.full((N_ROWS, N_COLS), 0.20, dtype=np.float32), fuel=np.full((N_ROWS, N_COLS), 0.75, dtype=np.float32))
    flat_terr["elev"] = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    st0 = _make_init_state([(31, 31)], radius=1)
    w_east_steady = [{"step": s, "speed_ms": 12.0, "wind_from_deg": 270.0} for s in range(32)]
    w_rev = [{"step": s, "speed_ms": 12.0, "wind_from_deg": (270.0 if s < 12 else 90.0)} for s in range(32)]
    r_steady = eng.simulate_trajectory(st0, w_east_steady, n_steps=28, seed=42, terrain=flat_terr)
    r_rev = eng.simulate_trajectory(st0, w_rev, n_steps=28, seed=42, terrain=flat_terr)
    burn_c_steady = float(np.argwhere(r_steady["final_state"] > 0)[:, 1].mean())
    burn_c_rev = float(np.argwhere(r_rev["final_state"] > 0)[:, 1].mean())
    results["1_sudden_wind_direction_reversal"] = {
        "mean_col_steady_east": round(burn_c_steady, 3),
        "mean_col_after_west_reversal": round(burn_c_rev, 3),
        "passed": bool(burn_c_rev < burn_c_steady - 0.5 and r_rev["invariant_violations"] == 0),
    }

    # 2. High-speed wind vs calm wind
    w_low = [{"step": s, "speed_ms": 1.5, "wind_from_deg": 75.0} for s in range(20)]
    w_high = [{"step": s, "speed_ms": 22.0, "wind_from_deg": 75.0} for s in range(20)]
    r_low_w = eng.simulate_trajectory(st0, w_low, n_steps=15, seed=42)
    r_high_w = eng.simulate_trajectory(st0, w_high, n_steps=15, seed=42)
    ha_low_w = r_low_w["burned_series_ha"][-1]
    ha_high_w = r_high_w["burned_series_ha"][-1]
    results["2_high_speed_wind"] = {
        "burned_ha_1_5_ms": ha_low_w,
        "burned_ha_22_0_ms": ha_high_w,
        "passed": bool(ha_high_w > ha_low_w * 1.5),
    }

    # 3 & 4. Very low vs nominal vs high fuel moisture
    w_nom = [{"step": s, "speed_ms": 9.0, "wind_from_deg": 75.0} for s in range(20)]
    t_dry = _clone_terrain_with_overrides(eng.terrain, moist=np.full((N_ROWS, N_COLS), 0.05, dtype=np.float32))
    t_nom = _clone_terrain_with_overrides(eng.terrain, moist=np.full((N_ROWS, N_COLS), 0.35, dtype=np.float32))
    t_wet = _clone_terrain_with_overrides(eng.terrain, moist=np.full((N_ROWS, N_COLS), 0.92, dtype=np.float32))
    ha_dry = eng.simulate_trajectory(st0, w_nom, n_steps=15, seed=42, terrain=t_dry)["burned_series_ha"][-1]
    ha_nom = eng.simulate_trajectory(st0, w_nom, n_steps=15, seed=42, terrain=t_nom)["burned_series_ha"][-1]
    ha_wet = eng.simulate_trajectory(st0, w_nom, n_steps=15, seed=42, terrain=t_wet)["burned_series_ha"][-1]
    results["3_very_low_fuel_moisture"] = {
        "burned_ha_moist_0_05": ha_dry,
        "burned_ha_moist_0_35": ha_nom,
        "passed": bool(ha_dry > ha_nom),
    }
    results["4_high_fuel_moisture"] = {
        "burned_ha_moist_0_92": ha_wet,
        "burned_ha_moist_0_35": ha_nom,
        "passed": bool(ha_wet < ha_nom),
    }

    # 5. Missing sensor region (blind central patch around fire core)
    tp_cal = eng.tp_clean[eng.tp_clean["scenario_id"] == "CAL01"].copy()
    mask_gap = tp_cal["row"].between(24, 38) & tp_cal["col"].between(24, 38)
    tp_gap = tp_cal[~mask_gap].copy()
    out_gap = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=20, seed=42, tp_override=tp_gap)
    patch_cov = float(out_gap["obs_coverage"][24:39, 24:39].max())
    patch_aff = float(out_gap["p_affected_now"][24:39, 24:39].max())
    patch_new6 = float(out_gap["p_new_affected_6"][20:42, 20:42].max())
    results["5_missing_sensor_regions"] = {
        "patch_obs_coverage_max": round(patch_cov, 4),
        "patch_max_p_affected": round(patch_aff, 4),
        "patch_max_p_new6": round(patch_new6, 4),
        "passed": bool(patch_cov == 0.0 and patch_aff > 0.50 and patch_new6 > 0.05),
    }

    # 6. Contradictory sensor observations at an active frontier region (31, 35)
    # Using official calibrated source IDs: DRONE_A vs DRONE_B
    tp_conc = tp_cal.iloc[0:0].copy()
    tp_conf = tp_cal.iloc[0:0].copy()
    rows_conc = [
        {"packet_id": "C1", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_A", "val": 0.94, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
        {"packet_id": "C2", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_B", "val": 0.91, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
    ]
    rows_conf = [
        {"packet_id": "X1", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_A", "val": 0.96, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
        {"packet_id": "X2", "scenario_id": "CAL01", "event_step": 30, "available_step": 30, "cell_id": "C2019", "row": 31, "col": 35, "source_id": "DRONE_B", "val": 0.04, "thermal_unit": "norm", "quality_hint": 0.9, "is_valid": 1},
    ]
    tp_conc = pd.concat([tp_conc, pd.DataFrame(rows_conc)], ignore_index=True)
    tp_conf = pd.concat([tp_conf, pd.DataFrame(rows_conf)], ignore_index=True)
    out_conc = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=16, seed=42, tp_override=tp_conc)
    out_conf = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=16, seed=42, tp_override=tp_conf)
    results["6_contradictory_sensor_observations"] = {
        "disagreement_concordant": round(float(out_conc["sensor_disagreement"][31, 35]), 4),
        "disagreement_conflicting": round(float(out_conf["sensor_disagreement"][31, 35]), 4),
        "obs_reliability_concordant": round(float(out_conc["observation_reliability"][31, 35]), 4),
        "obs_reliability_conflicting": round(float(out_conf["observation_reliability"][31, 35]), 4),
        "p_burning_concordant": round(float(out_conc["p_burning_now"][31, 35]), 4),
        "p_burning_conflicting": round(float(out_conf["p_burning_now"][31, 35]), 4),
        "passed": bool(
            out_conf["sensor_disagreement"][31, 35] > 0.35
            and out_conf["observation_reliability"][31, 35] < out_conc["observation_reliability"][31, 35]
            and out_conf["p_burning_now"][31, 35] < out_conc["p_burning_now"][31, 35]
        ),
    }

    # 7. Delayed observations + Future packet corruption invariance (pick active frontier burnable cell at t=35)
    o_at_35_base = eng.run_checkpoint_simulation("CAL01", 35, mode="sensor_assimilated_hybrid", n_ensemble=12, seed=42, tp_override=tp_cal)
    cand_del = np.argwhere(burnable & (o_at_35_base["p_burning_now"] > 0.12) & (o_at_35_base["p_burning_now"] < 0.65) & (o_at_35_base["p_affected_now"] < 0.75))
    dr_del, dc_del = (int(cand_del[0, 0]), int(cand_del[0, 1])) if len(cand_del) > 0 else (31, 35)
    cid_del = f"C{dr_del * N_COLS + dc_del:04d}"
    extra_del = pd.DataFrame([
        {"packet_id": "DEL_FUT_1", "scenario_id": "CAL01", "event_step": 33, "available_step": 35, "cell_id": cid_del, "row": dr_del, "col": dc_del, "source_id": "DRONE_A", "val": 0.99, "thermal_unit": "norm", "quality_hint": 0.95, "is_valid": 1},
        {"packet_id": "DEL_FUT_2", "scenario_id": "CAL01", "event_step": 55, "available_step": 55, "cell_id": "C2020", "row": 31, "col": 36, "source_id": "SAT_A", "val": 0.99, "thermal_unit": "norm", "quality_hint": 0.95, "is_valid": 1},
    ])
    tp_delayed = pd.concat([tp_cal, extra_del], ignore_index=True)
    invar_ok = True
    max_diff_30 = 0.0
    max_diff_34 = 0.0
    for m in SIMULATION_MODES:
        o_base30 = eng.run_checkpoint_simulation("CAL01", 30, mode=m, n_ensemble=16, seed=42, tp_override=tp_cal)
        o_del30 = eng.run_checkpoint_simulation("CAL01", 30, mode=m, n_ensemble=16, seed=42, tp_override=tp_delayed)
        d30 = max(float(np.max(np.abs(o_base30[f"p_{t}"] - o_del30[f"p_{t}"]))) for t in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"))
        max_diff_30 = max(max_diff_30, d30)

        o_base34 = eng.run_checkpoint_simulation("CAL01", 34, mode=m, n_ensemble=12, seed=42, tp_override=tp_cal)
        o_del34 = eng.run_checkpoint_simulation("CAL01", 34, mode=m, n_ensemble=12, seed=42, tp_override=tp_delayed)
        d34 = max(float(np.max(np.abs(o_base34[f"p_{t}"] - o_del34[f"p_{t}"]))) for t in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"))
        max_diff_34 = max(max_diff_34, d34)
        if d30 > 1e-6 or d34 > 1e-6:
            invar_ok = False
    # Verify delayed packet activates cleanly once cutoff reaches available_step=35
    o_at_35_del = eng.run_checkpoint_simulation("CAL01", 35, mode="sensor_assimilated_hybrid", n_ensemble=12, seed=42, tp_override=tp_delayed)
    obs_entered_35 = bool(
        o_at_35_del["obs_count"][dr_del, dc_del] > o_at_35_base["obs_count"][dr_del, dc_del]
        and o_at_35_del["p_burning_now"][dr_del, dc_del] > o_at_35_base["p_burning_now"][dr_del, dc_del]
    )
    results["7_delayed_observations"] = {
        "probe_cell": cid_del,
        "max_diff_at_cutoff_30_all_modes": round(max_diff_30, 8),
        "max_diff_at_cutoff_34_before_available_all_modes": round(max_diff_34, 8),
        "delayed_packet_entered_at_cutoff_35": obs_entered_35,
        "p_burning_before_vs_after_35": [round(float(o_at_35_base["p_burning_now"][dr_del, dc_del]), 4), round(float(o_at_35_del["p_burning_now"][dr_del, dc_del]), 4)],
        "passed": bool(invar_ok and obs_entered_35),
    }

    # 8. Unobserved fire-front regions
    dist_c = np.hypot(tp_cal["row"] - 31, tp_cal["col"] - 31)
    tp_front_blind = tp_cal[dist_c <= 3.0].copy()
    o_fb_c = eng.run_checkpoint_simulation("CAL01", 30, mode="hybrid_physics_ml", n_ensemble=20, seed=42, tp_override=tp_front_blind)
    o_fb_d = eng.run_checkpoint_simulation("CAL01", 30, mode="sensor_assimilated_hybrid", n_ensemble=20, seed=42, tp_override=tp_front_blind)
    outer_ring = np.zeros((N_ROWS, N_COLS), dtype=bool)
    rr_g, cc_g = np.ogrid[:N_ROWS, :N_COLS]
    outer_ring = (np.hypot(rr_g - 31, cc_g - 31) > 4.0) & burnable
    results["8_unobserved_fire_front_regions"] = {
        "max_new6_outer_mode_c": round(float(o_fb_c["p_new_affected_6"][outer_ring].max()), 4),
        "max_new6_outer_mode_d": round(float(o_fb_d["p_new_affected_6"][outer_ring].max()), 4),
        "passed": bool(o_fb_c["p_new_affected_6"][outer_ring].max() > 0.10 and o_fb_d["p_new_affected_6"][outer_ring].max() > 0.10),
    }

    # 9. Non-burnable terrain invariant
    rock_mask = ~burnable
    rock_max_all_modes = 0.0
    for m in SIMULATION_MODES:
        o_m = eng.run_checkpoint_simulation("CAL01", 30, mode=m, n_ensemble=16, seed=42)
        for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6", "physical_spread_prob", "hybrid_transition_prob"):
            rock_max_all_modes = max(rock_max_all_modes, float(np.max(o_m[k][rock_mask])))
    results["9_non_burnable_terrain"] = {
        "rock_cell_count": int(rock_mask.sum()),
        "max_prob_or_hazard_on_rock": rock_max_all_modes,
        "passed": bool(rock_max_all_modes == 0.0),
    }

    # 10. Fire near grid boundaries (all 4 corners)
    st_corners = _make_init_state([(0, 0), (0, 63), (63, 0), (63, 63)], radius=0)
    r_bnd = eng.simulate_trajectory(st_corners, w_nom, n_steps=12, seed=42, terrain=flat_terr)
    valid_vals = set(np.unique(r_bnd["final_state"]).tolist()).issubset({0, 1, 2})
    results["10_fire_near_grid_boundaries"] = {
        "final_burned_ha": r_bnd["burned_series_ha"][-1],
        "invariant_violations": r_bnd["invariant_violations"],
        "valid_cell_states": valid_vals,
        "passed": bool(r_bnd["burned_series_ha"][-1] > 4 and r_bnd["invariant_violations"] == 0 and valid_vals),
    }

    # 11. Isolated ignition surrounded by rock barrier
    iso_burnable = np.ones((N_ROWS, N_COLS), dtype=bool)
    rr_g, cc_g = np.meshgrid(np.arange(N_ROWS), np.arange(N_COLS), indexing="ij")
    ring_rock = (np.maximum(np.abs(rr_g - 31), np.abs(cc_g - 31)) == 2)
    iso_burnable[ring_rock] = False
    t_iso = _clone_terrain_with_overrides(flat_terr, burnable=iso_burnable)
    r_iso = eng.simulate_trajectory(_make_init_state([(31, 31)], radius=0), w_high, n_steps=20, seed=42, terrain=t_iso)
    outside = np.maximum(np.abs(rr_g - 31), np.abs(cc_g - 31)) >= 2
    outside_ignited = int((r_iso["final_state"][outside] > 0).sum())
    results["11_isolated_ignition"] = {
        "outside_barrier_ignitions": outside_ignited,
        "inside_burned": int((r_iso["final_state"][~outside] > 0).sum()),
        "passed": bool(outside_ignited == 0 and r_iso["invariant_violations"] == 0),
    }

    # 12. Multiple simultaneous ignition points
    st_single = _make_init_state([(31, 31)], radius=0)
    st_multi = _make_init_state([(15, 15), (31, 31), (48, 48)], radius=0)
    ha_single = eng.simulate_trajectory(st_single, w_nom, n_steps=12, seed=42, terrain=flat_terr)["burned_series_ha"][-1]
    r_multi = eng.simulate_trajectory(st_multi, w_nom, n_steps=12, seed=42, terrain=flat_terr)
    ha_multi = r_multi["burned_series_ha"][-1]
    results["12_multiple_simultaneous_ignition_points"] = {
        "burned_ha_1_ignition": ha_single,
        "burned_ha_3_ignitions": ha_multi,
        "passed": bool(ha_multi >= 2.0 * ha_single and r_multi["invariant_violations"] == 0),
    }

    # 13. Existing burned regions (scar must remain burned & unburned barrier blocks re-ignition)
    st_scar = _make_init_state([(31, 29)], radius=0)
    st_scar[27:36, 30:33] = 2  # Pre-burned barrier directly downwind under west wind (270 deg)
    r_scar = eng.simulate_trajectory(st_scar, w_east_steady, n_steps=18, seed=42, terrain=flat_terr)
    scar_preserved = bool(np.all(r_scar["final_state"][27:36, 30:33] == 2))
    crossed_scar = int((r_scar["final_state"][27:36, 33:40] > 0).sum())
    results["13_existing_burned_regions"] = {
        "preburned_cells_preserved_count": int((r_scar["final_state"][27:36, 30:33] == 2).sum()),
        "preburned_cells_never_reverted": scar_preserved,
        "ignitions_across_scar_patch": crossed_scar,
        "invariant_violations": r_scar["invariant_violations"],
        "passed": bool(scar_preserved and r_scar["invariant_violations"] == 0),
    }

    # 14. Fireline propagation under active suppression (firebreak + water retardant)
    st_sup = _make_init_state([(31, 28)], radius=1)
    fb_mask = np.zeros((N_ROWS, N_COLS), dtype=bool)
    fb_mask[24:39, 31:33] = True
    wr_mask = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
    wr_mask[24:39, 33:35] = 0.90
    r_uncont = eng.simulate_trajectory(st_sup, w_east_steady, n_steps=18, seed=42, terrain=flat_terr)
    r_supp = eng.simulate_trajectory(st_sup, w_east_steady, n_steps=18, seed=42, terrain=flat_terr, firebreak_mask=fb_mask, water_retardant=wr_mask)
    fb_ignited = int(((r_supp["final_state"][fb_mask] == 1) | (r_supp["final_state"][fb_mask] == 2)).sum())
    results["14_fireline_propagation_under_active_suppression"] = {
        "uncontained_burned_ha": r_uncont["burned_series_ha"][-1],
        "suppressed_burned_ha": r_supp["burned_series_ha"][-1],
        "firebreak_cells_ignited": fb_ignited,
        "passed": bool(r_supp["burned_series_ha"][-1] < r_uncont["burned_series_ha"][-1] and fb_ignited == 0),
    }

    # 15. Long simulation stability (100 steps on official terrain)
    wp_cal = eng.wp_clean[eng.wp_clean["scenario_id"] == "CAL01"]
    from core.blackout_pipeline import reconstruct_causal_wind
    w_long = reconstruct_causal_wind(wp_cal, cutoff_step=72, max_step=100)
    st_c2015 = _make_init_state([(31, 31)], radius=0)
    ml_30 = eng._ml_outputs("CAL01", 30, tp_cal, wp_cal, eng.terrain)
    ml_haz = (1.0 - np.power(1.0 - np.clip(ml_30["p_new_affected_3"], 0.0, 0.99), 1.0 / 3.0)).astype(np.float32)

    r_long_phys = eng.simulate_trajectory(st_c2015, w_long, n_steps=100, mode="physics_only", seed=42)
    r_long_hyb = eng.simulate_trajectory(st_c2015, w_long, n_steps=100, mode="hybrid_physics_ml", seed=42, ml_step_hazard=ml_haz, ml_step_beta=0.15)
    mono_phys = bool(np.all(np.diff(r_long_phys["burned_series_ha"]) >= 0))
    mono_hyb = bool(np.all(np.diff(r_long_hyb["burned_series_ha"]) >= 0))
    bounded = (
        0 <= r_long_phys["burned_series_ha"][-1] <= 3890
        and 0 <= r_long_hyb["burned_series_ha"][-1] <= 3890
        and np.isfinite(r_long_hyb["last_step_final_prob"]).all()
        and 0.0 <= float(r_long_hyb["last_step_final_prob"].min())
        and float(r_long_hyb["last_step_final_prob"].max()) <= 1.0
    )
    results["15_long_simulation_stability"] = {
        "steps": 100,
        "phys_final_burned_ha": r_long_phys["burned_series_ha"][-1],
        "phys_final_burning_cells": r_long_phys["burning_series_cells"][-1],
        "hyb_final_burned_ha": r_long_hyb["burned_series_ha"][-1],
        "hyb_final_burning_cells": r_long_hyb["burning_series_cells"][-1],
        "monotonic_affected_area_phys": mono_phys,
        "monotonic_affected_area_hyb": mono_hyb,
        "phys_invariant_violations": r_long_phys["invariant_violations"],
        "hyb_invariant_violations": r_long_hyb["invariant_violations"],
        "passed": bool(mono_phys and mono_hyb and bounded and r_long_phys["invariant_violations"] == 0 and r_long_hyb["invariant_violations"] == 0),
    }

    all_passed = all(v["passed"] for v in results.values())
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "all_15_redteam_experiments_passed": bool(all_passed),
        "experiments_count": len(results),
        "passed_count": int(sum(1 for v in results.values() if v["passed"])),
        "experiments": results,
    }

    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "stage5_redteam_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    rep = run_stage5_redteam_suite(save=True)
    print(json.dumps({
        "all_passed": rep["all_15_redteam_experiments_passed"],
        "passed_count": rep["passed_count"],
        "summary": {k: v["passed"] for k, v in rep["experiments"].items()},
    }, indent=2))
