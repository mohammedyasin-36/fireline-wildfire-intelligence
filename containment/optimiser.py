"""Stage 7: Multi-Objective Resource Optimisation & Partial-Observability Dispatch.

Implements and evaluates explicit multi-objective formulation:
    J = w1 * A + w2 * T + w3 * R + w4 * D
where:
    A = total burned area (ha)
    T = containment time (min)
    R = resource consumption (cells suppressed)
    D = total unit travel distance (km)

Compares four policies under identical resources (U1..U6 immutable), seeds,
wind, and initial states across both Full Observability and THE BLACKOUT
Causal Partial Observability (available_step <= step & event_step <= step):
  1. none
  2. baseline_nearest (nearest available unit)
  3. greedy_risk_aware (Stage 6 Priority_j greedy)
  4. hungarian_optimised (Stage 7 bipartite receding-horizon linear_sum_assignment)

Notice: (w1, w2, w3, w4) are explicitly documented design choices evaluated
across three sensitivity profiles rather than claimed as official scoring weights.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.optimize import linear_sum_assignment

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    INIT_COL,
    INIT_ROW,
    N_COLS,
    N_ROWS,
    clean_thermal_packets,
    clean_weather_packets,
    load_and_clean_terrain,
    reconstruct_causal_wind,
    train_transition_model,
)
from containment.mas_engine import (
    Stage6MultiAgentSystem,
    compute_priority_components,
    load_official_resources,
    terrain_astar_route,
)
from simulation.hybrid_engine import (
    ca_single_step,
    compute_pairwise_neighbor_probs,
    wind_from_deg_to_unit,
)

REPORTS_DIR = config.BASE_DIR / "reports"

OBJECTIVE_WEIGHT_PROFILES = {
    "balanced_default": {"w1_area": 1.0, "w2_time": 0.25, "w3_resource": 0.50, "w4_distance": 4.0},
    "area_first": {"w1_area": 2.0, "w2_time": 0.30, "w3_resource": 0.15, "w4_distance": 1.0},
    "travel_conserving": {"w1_area": 1.0, "w2_time": 0.15, "w3_resource": 0.80, "w4_distance": 10.0},
}


def compute_objective_j(
    burned_area_ha: float,
    containment_time_min: float,
    cells_suppressed: float,
    total_travel_km: float,
    weights: dict[str, float],
) -> float:
    return round(
        float(
            weights["w1_area"] * burned_area_ha
            + weights["w2_time"] * containment_time_min
            + weights["w3_resource"] * cells_suppressed
            + weights["w4_distance"] * total_travel_km
        ),
        2,
    )


class CausalBeliefTracker:
    """Strictly causal 1-step forward physics + sensor-packet Bayesian belief tracker.

    Operates independently of ground truth `st`: advances belief from initial C2015
    using causal wind `causal_ws[step]` and pairwise logistic spread probabilities, then
    assimilates ONLY packets with `available_step <= step & event_step <= step`.
    Also clears cells where response units report local suppression/clear verification.
    """

    def __init__(self, terrain: dict, transition_model, burn_life: int = 7, prob_scale: float = 0.88):
        self.terrain = terrain
        self.transition_model = transition_model
        self.burnable = terrain["burnable"]
        self.burn_life = burn_life
        self.prob_scale = prob_scale
        self.b_burn = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        self.b_aff = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        self.b_burn[INIT_ROW, INIT_COL] = 1.0
        self.b_aff[INIT_ROW, INIT_COL] = 1.0
        self.uncertainty = np.zeros((N_ROWS, N_COLS), dtype=np.float32)

    def mark_suppressed(self, r: int, c: int, radius: int = 1) -> None:
        r0, r1 = max(0, r - radius), min(N_ROWS, r + radius + 1)
        c0, c1 = max(0, c - radius), min(N_COLS, c + radius + 1)
        self.b_burn[r0:r1, c0:c1] = 0.0
        self.b_aff[r0:r1, c0:c1] = np.maximum(self.b_aff[r0:r1, c0:c1], 0.5)
        self.uncertainty[r0:r1, c0:c1] *= 0.2

    def observe_local_vicinity(self, r: int, c: int, true_state: np.ndarray, radius: int = 3) -> None:
        """Causal field-unit local line-of-sight observation (~300m around physical unit location)."""
        r0, r1 = max(0, r - radius), min(N_ROWS, r + radius + 1)
        c0, c1 = max(0, c - radius), min(N_COLS, c + radius + 1)
        local_burn = (true_state[r0:r1, c0:c1] == 1).astype(np.float32)
        local_aff = (true_state[r0:r1, c0:c1] > 0).astype(np.float32)
        self.b_burn[r0:r1, c0:c1] = np.where(self.burnable[r0:r1, c0:c1], local_burn, 0.0)
        self.b_aff[r0:r1, c0:c1] = np.where(self.burnable[r0:r1, c0:c1], np.maximum(self.b_aff[r0:r1, c0:c1], local_aff), 0.0)
        self.uncertainty[r0:r1, c0:c1] = 0.05

    def step(self, tp_scen: pd.DataFrame, step_idx: int, causal_wind_step: dict) -> tuple[np.ndarray, np.ndarray]:
        probs = compute_pairwise_neighbor_probs(
            self.terrain, self.transition_model, causal_wind_step, prob_scale=self.prob_scale
        )
        stay = np.ones((N_ROWS, N_COLS), dtype=np.float32)
        from simulation.hybrid_engine import NEIGHBORS as HYB_NEIGHBORS
        for ni, (dr, dc, _) in enumerate(HYB_NEIGHBORS):
            sr0, sr1 = max(0, -dr), N_ROWS - max(0, dr)
            sc0, sc1 = max(0, -dc), N_COLS - max(0, dc)
            dr0, dr1 = max(0, dr), N_ROWS - max(0, -dr)
            dc0, dc1 = max(0, dc), N_COLS - max(0, -dc)
            sb = self.b_burn[sr0:sr1, sc0:sc1]
            stay[dr0:dr1, dc0:dc1] *= np.clip(1.0 - sb * probs[ni], 0.02, 1.0)

        p_new_ign = (1.0 - stay) * np.clip(1.0 - self.b_aff, 0.0, 1.0) * self.burnable
        decay = 1.0 / max(self.burn_life, 2)
        next_burn = np.clip(self.b_burn * (1.0 - decay) + p_new_ign, 0.0, 1.0)
        next_aff = np.clip(np.maximum(self.b_aff, next_burn + 0.1 * self.b_burn), 0.0, 1.0)

        avail = tp_scen[
            (tp_scen["available_step"] <= step_idx)
            & (tp_scen["event_step"] <= step_idx)
            & tp_scen["val"].notna()
        ]
        recent = avail[avail["event_step"] >= max(0, step_idx - 2)]
        obs_cnt = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        obs_val = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
        if len(recent) > 0:
            rr = recent["row"].to_numpy(dtype=np.int32)
            cc = recent["col"].to_numpy(dtype=np.int32)
            vv = np.clip(recent["val"].to_numpy(dtype=np.float32), 0.0, 1.0)
            qq = np.clip(recent["quality_hint"].to_numpy(dtype=np.float32), 0.2, 1.0)
            np.add.at(obs_val, (rr, cc), vv * qq)
            np.add.at(obs_cnt, (rr, cc), qq)

        obs_mean = np.where(obs_cnt > 0, obs_val / np.maximum(obs_cnt, 1e-6), 0.0)
        obs_w = np.clip(0.50 * (obs_cnt / (obs_cnt + 1.0)), 0.0, 0.45)
        next_burn = np.where(obs_cnt > 0, (1.0 - obs_w) * next_burn + obs_w * obs_mean, next_burn)
        next_aff = np.maximum(next_aff, next_burn)

        self.b_burn = np.where(self.burnable, np.clip(next_burn, 0.0, 1.0), 0.0).astype(np.float32)
        self.b_aff = np.where(self.burnable, np.clip(next_aff, 0.0, 1.0), 0.0).astype(np.float32)
        obs_gap = 1.0 - np.clip(obs_cnt / 2.0, 0.0, 1.0)
        self.uncertainty = np.where(
            self.burnable,
            np.clip(4.0 * self.b_burn * (1.0 - self.b_burn) * (0.40 + 0.60 * obs_gap), 0.0, 1.0),
            0.0,
        ).astype(np.float32)
        return self.b_burn, self.uncertainty


def _select_hungarian_targets(
    mas: Stage6MultiAgentSystem,
    ready_units: list,
    cand_rc: np.ndarray,
    priority_map: np.ndarray,
    uncertainty_map: np.ndarray,
    terrain: dict,
    fire_state: np.ndarray,
    weights: dict[str, float],
) -> None:
    """Solves constrained bipartite assignment via scipy.optimize.linear_sum_assignment."""
    if not ready_units or len(cand_rc) == 0:
        return

    cr, cc = cand_rc[:, 0], cand_rc[:, 1]
    prio_vals = priority_map[cr, cc]
    unc_vals = uncertainty_map[cr, cc]

    # Diverse top global candidates + per-unit accessible frontier candidates (max 18 candidates)
    cand_dict: dict[tuple[int, int], float] = {}
    for idx in np.argsort(-prio_vals):
        pt = (int(cr[idx]), int(cc[idx]))
        if len(cand_rc) > 12 and any(max(abs(pt[0] - pr), abs(pt[1] - pc)) <= 2 for pr, pc in cand_dict):
            continue
        cand_dict[pt] = float(prio_vals[idx])
        if len(cand_dict) >= 12:
            break

    max_p = max(float(prio_vals.max()), 1e-6)
    for u in ready_units:
        if u.assigned_target is not None:
            tr0, tc0 = u.assigned_target
            if fire_state[tr0, tc0] == 1 or priority_map[tr0, tc0] > 0.25 * max_p:
                cand_dict[(tr0, tc0)] = max(cand_dict.get((tr0, tc0), 0.0), float(priority_map[tr0, tc0]))
        t_u = np.hypot(cr - u.r, cc - u.c) * config.CELL_SIZE_M / max(u.speed_m_per_min, 1e-6)
        u_util = 0.65 * (prio_vals / max_p) + 0.20 * unc_vals - 0.03 * t_u
        for idx in np.argsort(-u_util)[:4]:
            pt = (int(cr[idx]), int(cc[idx]))
            if pt not in cand_dict and (all(max(abs(pt[0] - pr), abs(pt[1] - pc)) >= 2 for pr, pc in cand_dict) or len(cand_dict) < 16):
                cand_dict[pt] = float(prio_vals[idx])

    cands = list(cand_dict.keys())
    max_c_prio = max(cand_dict.values()) if cand_dict else 1.0
    dist_penalty_scale = weights["w4_distance"] / max(weights["w1_area"], 0.1)

    cost = np.zeros((len(ready_units), len(cands)), dtype=np.float64)
    travel_pen = 0.06 * min(weights["w4_distance"] / max(weights["w1_area"], 0.1), 10.0)
    for ui, u in enumerate(ready_units):
        for ci, (tr, tc) in enumerate(cands):
            d_km = np.hypot(tr - u.r, tc - u.c) * config.CELL_SIZE_M / 1000.0
            travel_ticks = (d_km * 1000.0 / max(u.speed_m_per_min, 1e-6)) / config.DT_MINUTES
            norm_prio = cand_dict[(tr, tc)] / max(max_c_prio, 1e-6)
            hyst = -0.35 if u.assigned_target == (tr, tc) else 0.0
            unc_bonus = 0.12 * float(uncertainty_map[tr, tc])
            cost[ui, ci] = travel_ticks * (1.0 + travel_pen) - (0.60 * norm_prio + unc_bonus) + hyst

    r_ind, c_ind = linear_sum_assignment(cost)
    for ui, ci in zip(r_ind, c_ind):
        u = ready_units[ui]
        tgt = cands[ci]
        if u.assigned_target != tgt or not u.route:
            u.assigned_target = tgt
            start_rc = (int(round(u.r)), int(round(u.c)))
            u.route = terrain_astar_route(start_rc, tgt, terrain, fire_state)
        u.mission_status = "en_route"


def run_stage7_policy(
    terrain: dict,
    transition_model,
    resources_df: pd.DataFrame,
    wind_true: list[dict],
    causal_ws: list[dict],
    tp_scen: pd.DataFrame,
    policy: str,
    weights: dict[str, float],
    partial_observability: bool = False,
    burn_life: int = 7,
    prob_scale: float = 0.88,
    max_ticks: int = 72,
    seed: int = 42,
    start_intervention_step: int = 0,
    return_grid: bool = False,
) -> dict:
    """Runs one Stage 7 optimisation simulation returning exact A, T, R, D, J metrics."""
    mas = Stage6MultiAgentSystem(resources_df)
    burnable = terrain["burnable"]
    rng = np.random.default_rng(seed)

    st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    lf = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
    st[INIT_ROW, INIT_COL] = 1
    lf[INIT_ROW, INIT_COL] = burn_life

    tracker = CausalBeliefTracker(terrain, transition_model, burn_life=burn_life, prob_scale=prob_scale) if partial_observability else None
    containment_tick = None

    for step in range(1, max_ticks + 1):
        ws = wind_true[min(step, len(wind_true) - 1)]
        ws_plan = causal_ws[min(step, len(causal_ws) - 1)]

        if partial_observability and tracker is not None:
            for u in mas.units:
                tracker.observe_local_vicinity(int(round(u.r)), int(round(u.c)), st, radius=3)
            belief, unc_map = tracker.step(tp_scen, step, ws_plan)
            obs_fire_state = np.where(belief >= 0.25, 1, 0).astype(np.int8)
            obs_fire_state[~burnable] = 0
        else:
            belief = (st == 1).astype(np.float32)
            unc_map = np.zeros((N_ROWS, N_COLS), dtype=np.float32)
            obs_fire_state = st

        if policy != "none" and step >= start_intervention_step:
            ready = mas._refresh_cooldowns()
            cand_rc = np.argwhere(obs_fire_state == 1)
            if len(cand_rc) == 0 and partial_observability and float(belief.max()) > 0.05:
                top_i = np.argsort(-belief.ravel())[:18]
                cand_rc = np.array([(i // N_COLS, i % N_COLS) for i in top_i if belief.ravel()[i] > 0.04], dtype=int)

            if ready and len(cand_rc) > 0:
                if policy == "baseline_nearest":
                    mas.assign_baseline_nearest(ready, cand_rc, terrain, obs_fire_state)
                elif policy == "greedy_risk_aware":
                    p_comp = compute_priority_components(
                        obs_fire_state, terrain, ws_plan,
                        risk_grid=belief, uncertainty_grid=unc_map if partial_observability else None,
                    )
                    mas.assign_priority_risk_aware(ready, cand_rc, p_comp["priority"], terrain, obs_fire_state)
                elif policy == "hungarian_optimised":
                    p_comp = compute_priority_components(
                        obs_fire_state, terrain, ws_plan,
                        risk_grid=belief, uncertainty_grid=unc_map if partial_observability else None,
                    )
                    _select_hungarian_targets(
                        mas, ready, cand_rc, p_comp["priority"], unc_map,
                        terrain, obs_fire_state, weights,
                    )
                else:
                    raise ValueError(f"Unknown Stage 7 policy: {policy}")

                # Execute movement & suppression; update causal belief tracker at visited cells
                evs = mas.execute_unit_actions(ready, st, lf)
                if tracker is not None:
                    for u in mas.units:
                        if u.assigned_target is not None and np.hypot(u.assigned_target[0] - u.r, u.assigned_target[1] - u.c) <= 1.5:
                            tracker.mark_suppressed(int(round(u.r)), int(round(u.c)), radius=1)
                        elif any(ev["unit_id"] == u.unit_id for ev in evs):
                            tracker.mark_suppressed(int(round(u.r)), int(round(u.c)), radius=1)

        if not np.any(st == 1):
            containment_tick = step
            break

        probs = compute_pairwise_neighbor_probs(terrain, transition_model, ws, prob_scale=prob_scale)
        st, lf, _, _ = ca_single_step(st, lf, burnable, probs, rng, burn_life=burn_life, spread_jit=1.0)

    burned_ha = int((st > 0).sum())
    c_time_min = int((containment_tick or max_ticks) * 10)
    cells_sup = int(sum(u.cells_suppressed for u in mas.units))
    dist_km = round(sum(u.distance_m for u in mas.units) / 1000.0, 3)
    obj_j = compute_objective_j(burned_ha, c_time_min, cells_sup, dist_km, weights)

    out = {
        "policy": policy,
        "partial_observability": partial_observability,
        "burned_area_ha": burned_ha,
        "containment_time_min": c_time_min,
        "contained": containment_tick is not None,
        "cells_suppressed": cells_sup,
        "total_travel_km": dist_km,
        "objective_J": obj_j,
        "units_final": [u.to_dict() for u in mas.units],
    }
    if return_grid:
        out["final_state_grid"] = st.tolist()
    return out


def run_stage7_optimisation_suite(save: bool = True) -> dict:
    """Runs full Stage 7 multi-objective comparison & weight sensitivity analysis."""
    terrain, _ = load_and_clean_terrain(BLACKOUT_DIR)
    trans_lr, _ = train_transition_model(BLACKOUT_DIR)
    res_df = load_official_resources(BLACKOUT_DIR)
    wp_clean, _ = clean_weather_packets(BLACKOUT_DIR)
    tp_clean, _ = clean_thermal_packets(BLACKOUT_DIR)

    policies = ("none", "baseline_nearest", "greedy_risk_aware", "hungarian_optimised")
    default_w = OBJECTIVE_WEIGHT_PROFILES["balanced_default"]

    regimes = [
        ("full_obs_t0", 0, False),
        ("full_obs_t18", 18, False),
        ("blackout_partial_obs_t18", 18, True),
    ]
    benchmarks: dict[str, dict] = {}
    for rname, s_step, part_obs in regimes:
        benchmarks[rname] = {}
        for sid in ("CAL01", "BLIND01", "BLIND02"):
            wp_s = wp_clean[wp_clean["scenario_id"] == sid]
            tp_s = tp_clean[tp_clean["scenario_id"] == sid]
            wind_true = reconstruct_causal_wind(wp_s, cutoff_step=72, max_step=72)
            causal_ws = [reconstruct_causal_wind(wp_s, s, s)[-1] for s in range(73)]
            sc_res = {}
            for pol in policies:
                sc_res[pol] = run_stage7_policy(
                    terrain, trans_lr, res_df, wind_true, causal_ws, tp_s,
                    policy=pol, weights=default_w, partial_observability=part_obs,
                    burn_life=7, prob_scale=0.88, max_ticks=72, seed=42,
                    start_intervention_step=s_step,
                )
            base_a = sc_res["baseline_nearest"]["burned_area_ha"]
            opt_a = sc_res["hungarian_optimised"]["burned_area_ha"]
            base_j = sc_res["baseline_nearest"]["objective_J"]
            opt_j = sc_res["hungarian_optimised"]["objective_J"]
            sc_res["comparison_vs_baseline_nearest"] = {
                "area_reduction_pct": round(100.0 * (base_a - opt_a) / max(base_a, 1), 2),
                "area_delta_ha": opt_a - base_a,
                "objective_j_reduction_pct": round(100.0 * (base_j - opt_j) / max(base_j, 1e-6), 2),
                "travel_delta_km": round(sc_res["hungarian_optimised"]["total_travel_km"] - sc_res["baseline_nearest"]["total_travel_km"], 3),
            }
            benchmarks[rname][sid] = sc_res

    # Weight sensitivity sweep on BLIND01 t=18 partial observability (never using blind labels!)
    wp_b1 = wp_clean[wp_clean["scenario_id"] == "BLIND01"]
    tp_b1 = tp_clean[tp_clean["scenario_id"] == "BLIND01"]
    wt_b1 = reconstruct_causal_wind(wp_b1, cutoff_step=72, max_step=72)
    cw_b1 = [reconstruct_causal_wind(wp_b1, s, s)[-1] for s in range(73)]
    sensitivity = {}
    for pname, wcfg in OBJECTIVE_WEIGHT_PROFILES.items():
        sensitivity[pname] = run_stage7_policy(
            terrain, trans_lr, res_df, wt_b1, cw_b1, tp_b1,
            policy="hungarian_optimised", weights=wcfg, partial_observability=True,
            burn_life=7, prob_scale=0.88, max_ticks=72, seed=42, start_intervention_step=18,
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "Stage 7 — Multi-Objective Resource Optimisation",
        "objective_formula": "J = w1*A + w2*T + w3*R + w4*D",
        "weights_disclosure": "Weight profiles are explicit engineering design choices tested for sensitivity, not official competition weights.",
        "weight_profiles": OBJECTIVE_WEIGHT_PROFILES,
        "benchmarks": benchmarks,
        "weight_sensitivity_blind01_partial_obs_t18": {
            k: {m: v[m] for m in ("burned_area_ha", "containment_time_min", "cells_suppressed", "total_travel_km", "objective_J")}
            for k, v in sensitivity.items()
        },
    }
    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "stage7_optimisation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    rep = run_stage7_optimisation_suite(save=True)
    for rname, rdata in rep["benchmarks"].items():
        print(f"=== {rname} ===")
        for sid, sdata in rdata.items():
            print(sid, sdata["comparison_vs_baseline_nearest"])
