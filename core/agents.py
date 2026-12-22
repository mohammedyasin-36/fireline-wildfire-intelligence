from dataclasses import dataclass, field
import heapq
import numpy as np
from scipy.optimize import linear_sum_assignment
import config


@dataclass
class Agent:
    agent_id: str
    role: str
    r: int
    c: int
    base_r: int
    base_c: int
    speed: float
    max_capacity: float
    capacity: float
    cooldown_period: int
    sensor_range: int
    max_slope_deg: float
    cooldown_remaining: int = 0
    target: tuple[int, int] | None = None
    path: list[tuple[int, int]] = field(default_factory=list)
    status: str = "idle"
    distance_km: float = 0.0
    resource_used: float = 0.0
    actions_taken: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.agent_id,
            "role": self.role,
            "r": int(self.r),
            "c": int(self.c),
            "target": list(self.target) if self.target else None,
            "path": [[int(pr), int(pc)] for pr, pc in self.path[:12]],
            "capacity_pct": round(100.0 * self.capacity / max(self.max_capacity, 1e-6), 1),
            "cooldown": int(self.cooldown_remaining),
            "status": self.status,
            "distance_km": round(self.distance_km, 2),
            "resource_used": round(self.resource_used, 1),
        }


def astar_route(start: tuple[int, int], goal: tuple[int, int],
                world: dict, fire_state: np.ndarray, role: str, max_slope: float) -> list[tuple[int, int]]:
    """Fast terrain-weighted A* pathfinding avoiding steep slopes & active fire for ground crews."""
    if start == goal:
        return []
    R, C = config.GRID_ROWS, config.GRID_COLS
    slope = world["slope"]
    roads = world["roads"]
    water = world["water"]

    open_heap = [(0.0, start)]
    came_from = {}
    g_score = {start: 0.0}
    closed = set()

    steps_limit = 600
    expansions = 0

    while open_heap and expansions < steps_limit:
        _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        if curr == goal:
            path = []
            while curr in came_from:
                path.append(curr)
                curr = came_from[curr]
            path.reverse()
            return path

        expansions += 1
        cr, cc = curr
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < R and 0 <= nc < C):
                continue
            if role == "crew":
                if slope[nr, nc] > max_slope or water[nr, nc] > 0.5:
                    continue
                if fire_state[nr, nc] == config.STATE_BURNING and (nr, nc) != goal:
                    continue
                step_cost = 0.65 if roads[nr, nc] > 0.5 else (1.0 + 0.04 * float(slope[nr, nc]))
            else:
                step_cost = 1.0

            move_dist = 1.414 if (dr != 0 and dc != 0) else 1.0
            tentative_g = g_score[curr] + step_cost * move_dist
            nxt = (nr, nc)
            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = curr
                g_score[nxt] = tentative_g
                h = abs(nr - goal[0]) + abs(nc - goal[1])
                heapq.heappush(open_heap, (tentative_g + h, nxt))
    return []


class MultiAgentCoordinator:
    """Coordinates Drones, Ground Crews, and Water Tankers with capacity, cooldown & optimisation."""

    def __init__(self, world: dict, strategy: str = "optimised_mas"):
        self.world = world
        self.strategy = strategy  # 'none', 'greedy', 'optimised_mas'
        self.agents: list[Agent] = []
        self._spawn_agents()
        self.water_cells = np.argwhere(world["water"] > 0.5)

    def _spawn_agents(self):
        # Place base stations along safe road/edge cells
        bases = [(6, 6), (56, 8), (8, 56), (56, 56), (32, 6), (32, 58), (6, 32)]
        idx = 0
        for role, spec in config.AGENT_SPECS.items():
            for i in range(spec["count"]):
                br, bc = bases[idx % len(bases)]
                idx += 1
                self.agents.append(Agent(
                    agent_id=f"{role}_{i + 1}",
                    role=role,
                    r=br, c=bc, base_r=br, base_c=bc,
                    speed=spec["speed"],
                    max_capacity=spec["capacity"],
                    capacity=spec["capacity"],
                    cooldown_period=spec["cooldown"],
                    sensor_range=spec["range"],
                    max_slope_deg=spec["max_slope_deg"],
                ))

    def _nearest_refill(self, r: int, c: int, role: str, base_r: int, base_c: int) -> tuple[int, int]:
        if role == "tanker" and len(self.water_cells) > 0:
            dists = (self.water_cells[:, 0] - r) ** 2 + (self.water_cells[:, 1] - c) ** 2
            best = self.water_cells[int(np.argmin(dists))]
            return int(best[0]), int(best[1])
        return base_r, base_c

    def _assign_targets(self, belief_state: np.ndarray, uncertainty: np.ndarray,
                        risk_cone: np.ndarray, static_risk: np.ndarray):
        burning_pts = np.argwhere(belief_state == config.STATE_BURNING)

        # 1. Drones: prioritize high uncertainty (fog) or active fire perimeter
        drones = [a for a in self.agents if a.role == "drone" and a.status != "refilling"]
        if drones:
            if float(uncertainty.max()) > 0.2:
                flat_idx = np.argsort(uncertainty.ravel())[::-1][:25]
                cand = [(int(i // config.GRID_COLS), int(i % config.GRID_COLS)) for i in flat_idx]
            elif len(burning_pts) > 0:
                cand = [(int(p[0]), int(p[1])) for p in burning_pts[::max(1, len(burning_pts) // 15)]]
            else:
                cand = []
            if cand:
                self._bipartite_assign(drones, cand, belief_state, priority_weights=None)

        if len(burning_pts) == 0:
            return

        # 2. Tankers: suppress highest-priority active burning cells
        tankers = [a for a in self.agents if a.role == "tanker" and a.status != "refilling"]
        if tankers:
            if self.strategy == "greedy":
                cand = [(int(p[0]), int(p[1])) for p in burning_pts[:30]]
                self._bipartite_assign(tankers, cand, belief_state, priority_weights=None)
            else:
                scores = (
                    self.world["asset_value"][burning_pts[:, 0], burning_pts[:, 1]]
                    * (1.0 + 2.0 * static_risk[burning_pts[:, 0], burning_pts[:, 1]])
                )
                top_idx = np.argsort(scores)[::-1][:24]
                cand = [(int(burning_pts[i, 0]), int(burning_pts[i, 1])) for i in top_idx]
                weights = scores[top_idx]
                self._bipartite_assign(tankers, cand, belief_state, priority_weights=weights)

        # 3. Ground Crews: cut firebreaks ahead of the 60-min predicted cone (optimised) or near fire (greedy)
        crews = [a for a in self.agents if a.role == "crew" and a.status != "refilling"]
        if crews:
            unburned_mask = (belief_state == config.STATE_UNBURNED) & (self.world["slope"] <= 38.0)
            if self.strategy == "optimised_mas" and float(risk_cone.max()) > 0.15:
                priority_map = (
                    unburned_mask.astype(np.float32)
                    * risk_cone
                    * (0.5 + 0.05 * self.world["asset_value"] + static_risk)
                )
                flat_idx = np.argsort(priority_map.ravel())[::-1][:30]
                cand = [(int(i // config.GRID_COLS), int(i % config.GRID_COLS))
                        for i in flat_idx if priority_map.ravel()[i] > 0.05]
                weights = np.array([priority_map[r, c] for r, c in cand], dtype=np.float32)
                if cand:
                    self._bipartite_assign(crews, cand, belief_state, priority_weights=weights)
            else:
                # Greedy baseline: pick unburned cells adjacent to active fire
                cand = []
                for p in burning_pts[:20]:
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = int(p[0] + dr), int(p[1] + dc)
                        if 0 <= nr < config.GRID_ROWS and 0 <= nc < config.GRID_COLS and unburned_mask[nr, nc]:
                            cand.append((nr, nc))
                            break
                if cand:
                    self._bipartite_assign(crews, cand[:20], belief_state, priority_weights=None)

    def _bipartite_assign(self, agents: list[Agent], candidates: list[tuple[int, int]],
                          fire_state: np.ndarray, priority_weights: np.ndarray | None):
        cost = np.zeros((len(agents), len(candidates)), dtype=np.float32)
        max_w = float(np.max(priority_weights)) if (priority_weights is not None and len(priority_weights) > 0) else 1.0
        for i, ag in enumerate(agents):
            for j, (tr, tc) in enumerate(candidates):
                dist = np.hypot(ag.r - tr, ag.c - tc)
                bonus = (15.0 * float(priority_weights[j]) / max(max_w, 1e-6)) if priority_weights is not None else 0.0
                cost[i, j] = dist - bonus

        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, ci in zip(row_ind, col_ind):
            ag = agents[ri]
            tgt = candidates[ci]
            if ag.target != tgt or not ag.path:
                ag.target = tgt
                ag.path = astar_route((ag.r, ag.c), tgt, self.world, fire_state, ag.role, ag.max_slope_deg)
                ag.status = "en_route"

    def step(self, sim, belief_state: np.ndarray, uncertainty: np.ndarray,
             risk_cone: np.ndarray, static_risk: np.ndarray) -> dict:
        if self.strategy == "none":
            return self.get_telemetry()

        # Re-plan every 2 ticks (20 min)
        if sim.tick % 2 == 1:
            self._assign_targets(belief_state, uncertainty, risk_cone, static_risk)

        for ag in self.agents:
            # Handle cooldown timer
            if ag.cooldown_remaining > 0:
                ag.cooldown_remaining -= 1
                ag.status = "cooldown"
                continue

            # Check operational capacity -> route to refill/recharge
            if ag.capacity <= 0.5 and ag.status != "refilling":
                refill_pt = self._nearest_refill(ag.r, ag.c, ag.role, ag.base_r, ag.base_c)
                ag.target = refill_pt
                ag.path = astar_route((ag.r, ag.c), refill_pt, self.world, belief_state, ag.role, ag.max_slope_deg)
                ag.status = "refilling"

            # Move along planned path according to speed constraint
            steps = max(1, int(round(ag.speed)))
            for _ in range(steps):
                if not ag.path:
                    break
                nr, nc = ag.path.pop(0)
                ag.distance_km += float(np.hypot(nr - ag.r, nc - ag.c)) * (config.CELL_SIZE_M / 1000.0)
                ag.r, ag.c = nr, nc
                if ag.role == "drone":
                    ag.capacity = max(0.0, ag.capacity - 1.0)

            # Execute action when arrived at target
            if ag.target and np.hypot(ag.r - ag.target[0], ag.c - ag.target[1]) <= max(1.5, ag.sensor_range if ag.role == "drone" else 1.5):
                if ag.status == "refilling":
                    ag.capacity = ag.max_capacity
                    ag.cooldown_remaining = ag.cooldown_period
                    ag.status = "idle"
                    ag.target = None
                elif ag.role == "tanker":
                    sim.drop_water(ag.r, ag.c, radius=1, amount=0.9)
                    ag.capacity = max(0.0, ag.capacity - 1.0)
                    ag.resource_used += 1000.0  # 1,000 litres per drop
                    ag.actions_taken += 1
                    ag.cooldown_remaining = ag.cooldown_period
                    ag.status = "suppressing"
                    ag.target = None
                elif ag.role == "crew":
                    cut = sim.cut_firebreak(ag.r, ag.c, radius=1)
                    ag.capacity = max(0.0, ag.capacity - 1.0)
                    ag.resource_used += float(max(cut, 1))
                    ag.actions_taken += 1
                    ag.cooldown_remaining = ag.cooldown_period
                    ag.status = "cutting_line"
                    ag.target = None
                elif ag.role == "drone":
                    ag.status = "scanning"
                    ag.target = None

        return self.get_telemetry()

    def get_drone_positions(self) -> list[tuple[int, int, int]]:
        return [(a.r, a.c, a.sensor_range) for a in self.agents if a.role == "drone"]

    def get_telemetry(self) -> dict:
        return {
            "strategy": self.strategy,
            "total_distance_km": round(sum(a.distance_km for a in self.agents), 2),
            "total_water_litres": round(sum(a.resource_used for a in self.agents if a.role == "tanker"), 1),
            "total_firebreak_ops": int(sum(a.actions_taken for a in self.agents if a.role == "crew")),
            "agents": [a.to_dict() for a in self.agents],
        }
