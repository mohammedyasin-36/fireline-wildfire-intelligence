"""Stage 5: Physics-Based Fire Propagation & Hybrid Simulation Package."""

from simulation.hybrid_engine import (
    DEFAULT_STAGE5_CONFIG,
    SIMULATION_MODES,
    STAGE5_CONFIG_PATH,
    Stage5SimulationEngine,
    build_hybrid_architecture_spec_and_freeze,
    ca_single_step,
    compute_pairwise_neighbor_probs,
    convex_log_odds_pool,
    math_dir_to_wind_from_deg,
    wind_from_deg_to_math_dir,
    wind_from_deg_to_unit,
)
from simulation.physics_audit import build_stage5_physics_audit

__all__ = [
    "DEFAULT_STAGE5_CONFIG",
    "SIMULATION_MODES",
    "STAGE5_CONFIG_PATH",
    "Stage5SimulationEngine",
    "build_hybrid_architecture_spec_and_freeze",
    "build_stage5_physics_audit",
    "ca_single_step",
    "compute_pairwise_neighbor_probs",
    "convex_log_odds_pool",
    "math_dir_to_wind_from_deg",
    "wind_from_deg_to_math_dir",
    "wind_from_deg_to_unit",
]
