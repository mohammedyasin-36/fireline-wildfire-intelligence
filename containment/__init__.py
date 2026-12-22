"""Stage 6 & Stage 7: Multi-Agent Firefighting System (U1..U6) and Resource Optimisation."""

from containment.mas_engine import (
    Stage6MultiAgentSystem,
    UnitAgent,
    compute_priority_components,
    grid_distance_m,
    load_official_resources,
    run_stage6_benchmark,
    terrain_astar_route,
    travel_time_min,
)
from containment.optimiser import (
    OBJECTIVE_WEIGHT_PROFILES,
    CausalBeliefTracker,
    compute_objective_j,
    run_stage7_optimisation_suite,
    run_stage7_policy,
)

__all__ = [
    "Stage6MultiAgentSystem",
    "UnitAgent",
    "compute_priority_components",
    "grid_distance_m",
    "load_official_resources",
    "run_stage6_benchmark",
    "terrain_astar_route",
    "travel_time_min",
    "OBJECTIVE_WEIGHT_PROFILES",
    "CausalBeliefTracker",
    "compute_objective_j",
    "run_stage7_optimisation_suite",
    "run_stage7_policy",
]
