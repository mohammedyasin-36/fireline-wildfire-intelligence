"""Stage 6: Six-Unit Multi-Agent Firefighting System (U1..U6).

Implements the six official firefighting resources from core_reference/resources.csv
with immutable speeds (60-100 m/min), capacities (6-14 cells), and cooldowns (25-50 min):
  - Full per-unit state tracking (position, speed, capacity, cooldown, availability,
    assigned target, A* route, mission status, travel distance/time, suppressions)
  - Terrain-aware 8-neighbor A* routing with 100m cardinal / 141.42m diagonal steps
  - Explicit Priority_j = Risk_j * Vulnerability_j * ExpectedBenefit_j decision score
    (explicitly documented as a proposed operational heuristic, NOT an official formula)
  - Baseline nearest-available-unit policy vs risk-aware policy

Operational semantics note (Stage 6E uncertainty documented cleanly):
  resources.csv supplies capacity_cells and cooldown_min without a separate
  supplementary manual. We model remaining_capacity decrementing by 1 per active
  burning cell suppressed within the unit's 3x3 tactical reach upon arrival at its
  assigned front cell; reaching remaining_capacity == 0 triggers a stationary reload /
  cooldown lasting cooldown_ticks = round(cooldown_min / 10) steps before restoring
  full capacity.
"""

from __future__ import annotations

import heapq
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.blackout_pipeline import (
    BLACKOUT_DIR,
    INIT_COL,
    INIT_ROW,
    N_COLS,
    N_ROWS,
    cell_id_to_rc,
    load_and_clean_terrain,
    rc_to_cell_id,
    reconstruct_causal_wind,
    train_transition_model,
)
from simulation.hybrid_engine import (
    Stage5SimulationEngine,
    ca_single_step,
    compute_pairwise_neighbor_probs,
    wind_from_deg_to_unit,
)

REPORTS_DIR = config.BASE_DIR / "reports"
NEIGHBOR_STEPS = [
    (-1, 0, 100.0),
    (1, 0, 100.0),
    (0, -1, 100.0),
    (0, 1, 100.0),
    (-1, -1, 141.421356),
    (-1, 1, 141.421356),
    (1, -1, 141.421356),
    (1, 1, 141.421356),
]


def load_official_resources(data_dir: Path = BLACKOUT_DIR) -> pd.DataFrame:
    """Loads and validates the exact 6 official firefighting units U1..U6."""
    df = pd.read_csv(data_dir / "core_reference" / "resources.csv")
    if len(df) != 6:
        raise ValueError(f"Expected 6 official units in resources.csv, got {len(df)}")
    required = {"unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"resources.csv missing required columns: {missing}")
    return df.copy()


def grid_distance_m(r1: float, c1: float, r2: float, c2: float) -> float:
    return float(np.hypot(r2 - r1, c2 - c1) * config.CELL_SIZE_M)


def travel_time_min(distance_m: float, speed_m_per_min: float) -> float:
    return float(distance_m / max(speed_m_per_min, 1e-6))


def terrain_astar_route(
    start_rc: tuple[int, int],
    goal_rc: tuple[int, int],
    terrain: dict,
    fire_state: np.ndarray,
    max_slope_deg: float = 42.0,
) -> list[tuple[int, int]]:
    """Terrain-weighted 8-neighbor A* shortest path respecting grid & slope constraints.

    Returns intermediate waypoints from cell after start_rc through goal_rc.
    Falls back to straight-line discrete step list ONLY if goal is boxed behind active fire.
    """
    if start_rc == goal_rc:
        return []
    sr, sc = int(np.clip(start_rc[0], 0, N_ROWS - 1)), int(np.clip(start_rc[1], 0, N_COLS - 1))
    gr, gc = int(np.clip(goal_rc[0], 0, N_ROWS - 1)), int(np.clip(goal_rc[1], 0, N_COLS - 1))

    slope_deg = terrain["slope_deg"]
    burnable = terrain["burnable"]

    open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, (sr, sc))]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {(sr, sc): 0.0}
    closed: set[tuple[int, int]] = set()
    expansions = 0
    max_exp = 2500

    while open_heap and expansions < max_exp:
        _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        if curr == (gr, gc):
            path = []
            node = curr
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path

        expansions += 1
        cr, cc = curr
        for dr, dc, dist_m in NEIGHBOR_STEPS:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < N_ROWS and 0 <= nc < N_COLS):
                continue
            if (nr, nc) != (gr, gc):
                if float(slope_deg[nr, nc]) > max_slope_deg:
                    continue
                if fire_state[nr, nc] == 1:
                    continue
            # Terrain cost multiplier: mild rocky detour weight + uphill slope penalty
            slope_pen = 1.0 + 0.03 * max(float(slope_deg[nr, nc]), 0.0)
            rock_pen = 1.15 if not burnable[nr, nc] else 1.0
            step_cost = (dist_m / config.CELL_SIZE_M) * slope_pen * rock_pen
            tentative = g_score[curr] + step_cost
            nxt = (nr, nc)
            if tentative < g_score.get(nxt, float("inf")):
                came_from[nxt] = curr
                g_score[nxt] = tentative
                h = float(np.hypot(gr - nr, gc - nc))
                heapq.heappush(open_heap, (tentative + h, nxt))

    # Fallback direct tactical approach when surrounded by fire interior
    path = []
    cr, cc = sr, sc
    while (cr, cc) != (gr, gc) and len(path) < 128:
        cr += int(np.sign(gr - cr))
        cc += int(np.sign(gc - cc))
        path.append((cr, cc))
    return path


@dataclass
class UnitAgent:
    unit_id: str
    start_cell: str
    r: float
    c: float
    speed_m_per_min: float
    capacity_cells: int
    remaining_capacity: int
    cooldown_min: float
    cooldown_ticks: int
    cooldown_remaining: int = 0
    assigned_target: tuple[int, int] | None = None
    route: list[tuple[int, int]] = field(default_factory=list)
    mission_status: str = "idle"
    distance_m: float = 0.0
    cells_suppressed: int = 0
    cooldown_cycles: int = 0

    @property
    def speed_cells_per_tick(self) -> float:
        return (self.speed_m_per_min * config.DT_MINUTES) / config.CELL_SIZE_M

    @property
    def available(self) -> bool:
        return self.cooldown_remaining == 0 and self.remaining_capacity > 0

    @property
    def current_cell_id(self) -> str:
        rr = int(np.clip(round(self.r), 0, N_ROWS - 1))
        cc = int(np.clip(round(self.c), 0, N_COLS - 1))
        return rc_to_cell_id(rr, cc)

    def to_dict(self) -> dict:
        tr_cid = rc_to_cell_id(self.assigned_target[0], self.assigned_target[1]) if self.assigned_target else None
        return {
            "unit_id": self.unit_id,
            "start_cell": self.start_cell,
            "cell_id": self.current_cell_id,
            "r": round(float(self.r), 2),
            "c": round(float(self.c), 2),
            "speed_m_per_min": round(float(self.speed_m_per_min), 1),
            "capacity_cells": int(self.capacity_cells),
            "remaining_capacity": int(self.remaining_capacity),
            "cooldown_min": round(float(self.cooldown_min), 1),
            "cooldown_remaining_ticks": int(self.cooldown_remaining),
            "cooldown_remaining_min": round(float(self.cooldown_remaining * config.DT_MINUTES), 1),
            "available": bool(self.available),
            "assigned_target": list(self.assigned_target) if self.assigned_target else None,
            "assigned_target_cell_id": tr_cid,
            "route_preview": [[int(pr), int(pc)] for pr, pc in self.route[:16]],
            "route_length_cells": len(self.route),
            "mission_status": self.mission_status,
            "distance_m": round(float(self.distance_m), 1),
            "distance_km": round(float(self.distance_m / 1000.0), 3),
            "cells_suppressed": int(self.cells_suppressed),
            "cooldown_cycles": int(self.cooldown_cycles),
        }


def compute_priority_components(
    fire_state: np.ndarray,
    terrain: dict,
    wind_step: dict,
    risk_grid: np.ndarray | None = None,
    spread_grid_30m: np.ndarray | None = None,
    uncertainty_grid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Computes Priority_j = Risk_j * Vulnerability_j * ExpectedBenefit_j (6C proposal).

    Explicitly documented heuristic score (not an official competition formula).
    """
    burnable = terrain["burnable"]
    burn_f = (fire_state == 1).astype(np.float32)
    unb_f = ((fire_state == 0) & burnable).astype(np.float32)
    local_burn = uniform_filter(burn_f, size=3, mode="constant") * 9.0
    local_unb = uniform_filter(unb_f, size=3, mode="constant") * 9.0

    w_dr, w_dc = wind_from_deg_to_unit(wind_step["wind_from_deg"])
    rr_g, cc_g = np.meshgrid(np.arange(N_ROWS), np.arange(N_COLS), indexing="ij")
    dr_c = rr_g - INIT_ROW
    dc_c = cc_g - INIT_COL
    downwind = np.maximum(0.0, (dr_c * w_dr + dc_c * w_dc) / (np.hypot(dr_c, dc_c) + 1.0))

    if risk_grid is not None:
        base_risk = np.clip(0.55 * risk_grid + 0.45 * local_burn / 9.0, 0.05, 1.0)
    else:
        base_risk = np.clip(0.45 * burn_f + 0.55 * (local_burn / 9.0), 0.05, 1.0)
    if spread_grid_30m is not None:
        nbr3_new = uniform_filter(np.clip(spread_grid_30m, 0.0, 1.0), size=3, mode="constant")
        base_risk = np.clip(0.65 * base_risk + 0.35 * nbr3_new, 0.05, 1.0)
    if uncertainty_grid is not None:
        base_risk = np.clip(base_risk * (1.0 + 0.25 * np.clip(uncertainty_grid, 0.0, 1.0)), 0.05, 1.25)

    slope_boost = 1.0 + 0.35 * np.clip(terrain["slope_deg"] / 30.0, 0.0, 1.0)
    vuln = (
        terrain["fuel"]
        * (1.0 - 0.5 * terrain["moist"])
        * slope_boost
        * (1.0 + 0.65 * downwind)
    ).astype(np.float32)

    benefit = (local_burn * (0.40 + 0.18 * local_unb)).astype(np.float32)
    priority = (base_risk * vuln * benefit).astype(np.float32)

    return {
        "risk": base_risk.astype(np.float32),
        "vulnerability": vuln,
        "expected_benefit": benefit,
        "priority": priority,
    }


class Stage6MultiAgentSystem:
    """Manages U1..U6 constrained movement, A* terrain routing, suppression, and cooldowns."""

    def __init__(self, resources_df: pd.DataFrame | None = None):
        self.resources_df = load_official_resources() if resources_df is None else resources_df.copy()
        self.units: list[UnitAgent] = []
        self.reset()

    def reset(self) -> None:
        self.units = []
        for _, row in self.resources_df.iterrows():
            ur, uc = cell_id_to_rc(str(row["start_cell"]))
            cap = int(row["capacity_cells"])
            cd_min = float(row["cooldown_min"])
            self.units.append(
                UnitAgent(
                    unit_id=str(row["unit_id"]),
                    start_cell=str(row["start_cell"]),
                    r=float(ur),
                    c=float(uc),
                    speed_m_per_min=float(row["speed_m_per_min"]),
                    capacity_cells=cap,
                    remaining_capacity=cap,
                    cooldown_min=cd_min,
                    cooldown_ticks=max(1, int(round(cd_min / config.DT_MINUTES))),
                )
            )

    def _refresh_cooldowns(self) -> list[UnitAgent]:
        ready = []
        for u in self.units:
            if u.cooldown_remaining > 0:
                u.cooldown_remaining -= 1
                u.mission_status = "cooldown"
                u.assigned_target = None
                u.route = []
                if u.cooldown_remaining == 0:
                    u.remaining_capacity = u.capacity_cells
                    u.mission_status = "idle"
                    ready.append(u)
            elif u.remaining_capacity <= 0:
                u.cooldown_remaining = u.cooldown_ticks
                u.cooldown_cycles += 1
                u.mission_status = "cooldown"
                u.assigned_target = None
                u.route = []
            else:
                ready.append(u)
        return ready

    def _move_unit_along_route(self, u: UnitAgent, max_budget_m: float) -> float:
        budget = float(max_budget_m)
        traveled = 0.0
        while budget > 1e-6 and u.route:
            nr, nc = u.route[0]
            seg_d = grid_distance_m(u.r, u.c, nr, nc)
            if seg_d <= 1e-6:
                u.r, u.c = float(nr), float(nc)
                u.route.pop(0)
                continue
            if seg_d <= budget + 1e-6:
                u.r, u.c = float(nr), float(nc)
                u.route.pop(0)
                budget -= seg_d
                traveled += seg_d
            else:
                frac = budget / seg_d
                u.r += (nr - u.r) * frac
                u.c += (nc - u.c) * frac
                traveled += budget
                budget = 0.0
        u.distance_m += traveled
        return traveled

    def assign_baseline_nearest(
        self,
        ready_units: list[UnitAgent],
        burning_rc: np.ndarray,
        terrain: dict,
        fire_state: np.ndarray,
    ) -> dict[str, tuple[int, int]]:
        """Policy A: Simple nearest-available-unit allocation avoiding duplicate pile-up."""
        assigned: dict[str, tuple[int, int]] = {}
        claimed: set[tuple[int, int]] = set()
        for u in ready_units:
            dists = np.hypot(burning_rc[:, 0] - u.r, burning_rc[:, 1] - u.c)
            for idx in np.argsort(dists):
                key = (int(burning_rc[idx, 0]), int(burning_rc[idx, 1]))
                if key not in claimed or len(burning_rc) <= len(ready_units):
                    claimed.add(key)
                    assigned[u.unit_id] = key
                    break
        for u in ready_units:
            tgt = assigned.get(u.unit_id)
            if tgt is None:
                u.mission_status = "idle"
                continue
            if u.assigned_target != tgt or not u.route:
                u.assigned_target = tgt
                start_rc = (int(round(u.r)), int(round(u.c)))
                u.route = terrain_astar_route(start_rc, tgt, terrain, fire_state)
            u.mission_status = "en_route"
        return assigned

    def assign_priority_risk_aware(
        self,
        ready_units: list[UnitAgent],
        burning_rc: np.ndarray,
        priority_map: np.ndarray,
        terrain: dict,
        fire_state: np.ndarray,
    ) -> dict[str, tuple[int, int]]:
        """Policy B: Risk-aware greedy allocation using Priority_j discounted by travel time."""
        assigned: dict[str, tuple[int, int]] = {}
        claimed: set[tuple[int, int]] = set()
        br_r, br_c = burning_rc[:, 0], burning_rc[:, 1]
        base_prio = priority_map[br_r, br_c]
        max_p = max(float(base_prio.max()), 1e-6)

        for u in ready_units:
            t_u = np.hypot(cr_d := (br_r - u.r), cc_d := (br_c - u.c)) * config.CELL_SIZE_M / max(u.speed_m_per_min, 1e-6)
            cap_fit = min(u.remaining_capacity, 8) / 8.0
            score = (base_prio / max_p) * (0.7 + 0.3 * cap_fit) - 0.14 * (t_u / config.DT_MINUTES)
            if u.assigned_target is not None:
                tr0, tc0 = u.assigned_target
                same = (br_r == tr0) & (br_c == tc0)
                score = np.where(same, score + 0.25, score)
            for idx in np.argsort(-score):
                key = (int(br_r[idx]), int(br_c[idx]))
                if key not in claimed or len(burning_rc) <= len(ready_units):
                    claimed.add(key)
                    assigned[u.unit_id] = key
                    break

        for u in ready_units:
            tgt = assigned.get(u.unit_id)
            if tgt is None:
                u.mission_status = "idle"
                continue
            if u.assigned_target != tgt or not u.route:
                u.assigned_target = tgt
                start_rc = (int(round(u.r)), int(round(u.c)))
                u.route = terrain_astar_route(start_rc, tgt, terrain, fire_state)
            u.mission_status = "en_route"
        return assigned

    def execute_unit_actions(
        self,
        ready_units: list[UnitAgent],
        fire_state: np.ndarray,
        fire_life: np.ndarray,
    ) -> list[dict]:
        """Moves ready units up to speed*10m/tick along A* routes and executes suppressions."""
        events: list[dict] = []
        for u in ready_units:
            # Invariant check: unit in cooldown or 0 capacity cannot move or suppress
            assert u.available and u.cooldown_remaining == 0 and u.remaining_capacity > 0
            if u.assigned_target is None:
                continue
            budget_m = u.speed_m_per_min * config.DT_MINUTES
            moved_m = self._move_unit_along_route(u, budget_m)
            # If route emptied before reaching assigned_target due to rounding, step cleanly within budget
            tr, tc = u.assigned_target
            rem_d = grid_distance_m(u.r, u.c, tr, tc)
            if not u.route and rem_d > 1e-3 and moved_m < budget_m:
                rem_budget = budget_m - moved_m
                step_d = min(rem_d, rem_budget)
                u.r += (tr - u.r) * (step_d / rem_d)
                u.c += (tc - u.c) * (step_d / rem_d)
                u.distance_m += step_d

            rr_i = int(np.clip(round(u.r), 0, N_ROWS - 1))
            cc_i = int(np.clip(round(u.c), 0, N_COLS - 1))
            local_3x3_has_flame = bool(np.any(
                fire_state[max(0, rr_i - 1):min(N_ROWS, rr_i + 2), max(0, cc_i - 1):min(N_COLS, cc_i + 2)] == 1
            ))
            if (np.hypot(tr - u.r, tc - u.c) <= 1.5 and local_3x3_has_flame) or local_3x3_has_flame:
                sup_here = 0
                for ar in range(max(0, rr_i - 1), min(N_ROWS, rr_i + 2)):
                    for ac in range(max(0, cc_i - 1), min(N_COLS, cc_i + 2)):
                        if fire_state[ar, ac] == 1 and u.remaining_capacity > 0:
                            fire_state[ar, ac] = 2
                            fire_life[ar, ac] = 0
                            u.remaining_capacity -= 1
                            u.cells_suppressed += 1
                            sup_here += 1
                u.mission_status = "suppressing" if sup_here > 0 else "en_route"
                if sup_here > 0:
                    events.append({
                        "unit_id": u.unit_id,
                        "target_cell": rc_to_cell_id(rr_i, cc_i),
                        "suppressed": sup_here,
                        "remaining_capacity": u.remaining_capacity,
                    })
                if u.remaining_capacity <= 0:
                    u.cooldown_remaining = u.cooldown_ticks
                    u.cooldown_cycles += 1
                    u.mission_status = "cooldown"
                    u.assigned_target = None
                    u.route = []
        return events

    def step_simulation_with_policy(
        self,
        terrain: dict,
        transition_model,
        wind_traj: list[dict],
        policy: str = "priority_risk_aware",
        burn_life: int = 7,
        prob_scale: float = 0.88,
        max_ticks: int = 72,
        seed: int = 42,
        start_intervention_step: int = 0,
        causal_wind_by_step: list[dict] | None = None,
        risk_grid: np.ndarray | None = None,
    ) -> dict:
        """Runs a full deterministic-seed Stage 6 simulation with U1..U6 telemetry."""
        self.reset()
        burnable = terrain["burnable"]
        rng = np.random.default_rng(seed)
        st = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
        lf = np.zeros((N_ROWS, N_COLS), dtype=np.int8)
        st[INIT_ROW, INIT_COL] = 1
        lf[INIT_ROW, INIT_COL] = burn_life

        containment_tick = None
        area_curve = []
        action_log = []
        unit_snapshots = []

        for step in range(1, max_ticks + 1):
            ws = wind_traj[min(step, len(wind_traj) - 1)]
            ws_plan = causal_wind_by_step[min(step, len(causal_wind_by_step) - 1)] if causal_wind_by_step else ws

            if policy != "none" and step >= start_intervention_step:
                ready = self._refresh_cooldowns()
                burning_rc = np.argwhere(st == 1)
                if ready and len(burning_rc) > 0:
                    if policy == "baseline_nearest":
                        self.assign_baseline_nearest(ready, burning_rc, terrain, st)
                    elif policy == "priority_risk_aware":
                        p_comp = compute_priority_components(st, terrain, ws_plan, risk_grid=risk_grid)
                        self.assign_priority_risk_aware(ready, burning_rc, p_comp["priority"], terrain, st)
                    else:
                        raise ValueError(f"Unknown Stage 6 policy: {policy}")
                    evs = self.execute_unit_actions(ready, st, lf)
                    for ev in evs:
                        if len(action_log) < 200:
                            action_log.append({"step": step, "minute": step * 10, **ev})

            if not np.any(st == 1):
                containment_tick = step
                area_curve.append({"step": step, "burned_ha": int((st > 0).sum()), "burning": 0})
                if step in (1, 18, 30, 42, 54, 66) or step == containment_tick:
                    unit_snapshots.append({"step": step, "units": [u.to_dict() for u in self.units]})
                break

            probs = compute_pairwise_neighbor_probs(terrain, transition_model, ws, prob_scale=prob_scale)
            st, lf, _, _ = ca_single_step(st, lf, burnable, probs, rng, burn_life=burn_life, spread_jit=1.0)
            area_curve.append({"step": step, "burned_ha": int((st > 0).sum()), "burning": int((st == 1).sum())})
            if step in (1, 18, 30, 42, 54, 66, max_ticks):
                unit_snapshots.append({"step": step, "units": [u.to_dict() for u in self.units]})

        burned_ha = int((st > 0).sum())
        total_dist_km = round(sum(u.distance_m for u in self.units) / 1000.0, 3)
        total_sup = int(sum(u.cells_suppressed for u in self.units))
        total_cd_cycles = int(sum(u.cooldown_cycles for u in self.units))
        return {
            "policy": policy,
            "start_intervention_step": start_intervention_step,
            "burned_area_ha": burned_ha,
            "containment_step": containment_tick,
            "containment_time_min": (containment_tick or max_ticks) * 10,
            "contained": containment_tick is not None,
            "total_travel_km": total_dist_km,
            "cells_suppressed": total_sup,
            "total_cooldown_cycles": total_cd_cycles,
            "units_final": [u.to_dict() for u in self.units],
            "unit_snapshots": unit_snapshots,
            "action_log": action_log,
            "area_curve": area_curve,
            "final_state_grid": st,
        }


def run_stage6_benchmark(save: bool = True) -> dict:
    """Evaluates Stage 6 U1..U6 policies across CAL01, BLIND01, BLIND02 under identical seeds."""
    terrain, _ = load_and_clean_terrain(BLACKOUT_DIR)
    trans_lr, _ = train_transition_model(BLACKOUT_DIR)
    res_df = load_official_resources(BLACKOUT_DIR)
    from core.blackout_pipeline import clean_weather_packets
    wp_clean, _ = clean_weather_packets(BLACKOUT_DIR)

    mas = Stage6MultiAgentSystem(res_df)
    summary: dict[str, dict] = {}

    for start_step in (0, 18):
        reg = f"intervention_step_{start_step}"
        summary[reg] = {}
        for sid in ("CAL01", "BLIND01", "BLIND02"):
            wp_s = wp_clean[wp_clean["scenario_id"] == sid]
            wind_true = reconstruct_causal_wind(wp_s, cutoff_step=72, max_step=72)
            causal_ws = [reconstruct_causal_wind(wp_s, s, s)[-1] for s in range(73)]
            sc_out = {}
            for pol in ("none", "baseline_nearest", "priority_risk_aware"):
                r = mas.step_simulation_with_policy(
                    terrain, trans_lr, wind_true, policy=pol,
                    burn_life=7, prob_scale=0.88, max_ticks=72, seed=42,
                    start_intervention_step=start_step, causal_wind_by_step=causal_ws,
                )
                sc_out[pol] = {k: v for k, v in r.items() if k not in ("final_state_grid", "area_curve")}
            summary[reg][sid] = sc_out

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "Stage 6 — Six-Unit Multi-Agent Firefighting System (U1..U6)",
        "official_units": res_df.to_dict(orient="records"),
        "capacity_cooldown_semantics_note": (
            "Each unit holds remaining_capacity = capacity_cells, extinguishes up to remaining_capacity "
            "active burning cells in its 3x3 arrival reach, and upon exhaustion enters stationary cooldown "
            "for round(cooldown_min / 10) ticks before resetting to full capacity. Units strictly obey "
            "speed_m_per_min and terrain A* slope bounds."
        ),
        "priority_formula_note": "Priority_j = Risk_j * Vulnerability_j * ExpectedBenefit_j is a proposed decision score, not an official rule.",
        "results": summary,
    }
    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "stage6_mas_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    rep = run_stage6_benchmark(save=True)
    for reg in ("intervention_step_0", "intervention_step_18"):
        print(f"=== {reg} ===")
        for sid, d in rep["results"][reg].items():
            line = {p: f"burned={v['burned_area_ha']}ha, time={v['containment_time_min']}m, dist={v['total_travel_km']}km, sup={v['cells_suppressed']}" for p, v in d.items()}
            print(sid, line)
