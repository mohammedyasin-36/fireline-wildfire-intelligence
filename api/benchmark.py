import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from core.agents import MultiAgentCoordinator
from core.perception import PerceptionGrid
from core.preprocess import load_processed_world
from core.sim import FireSimulator
from core.train_models import predict_grid_risk


def run_single_strategy(world: dict, static_risk: dict, strategy: str,
                        seed: int = config.RANDOM_SEED, max_ticks: int = 45,
                        ignition_pt: tuple[int, int] = (34, 24),
                        weather: dict | None = None) -> dict:
    sim = FireSimulator(world, weather=weather, seed=seed)
    sim.ignite(ignition_pt[0], ignition_pt[1], radius=1)
    perception = PerceptionGrid()
    coord = MultiAgentCoordinator(world, strategy=strategy)

    containment_tick = None
    for _ in range(max_ticks):
        perception.update(sim.state, sim.weather.get("fog_level", 0.0), coord.get_drone_positions())
        risk_cone = sim.predict_future_cone(horizon_ticks=6, runs=6) if strategy == "optimised_mas" and sim.tick % 2 == 1 else (sim.state == config.STATE_BURNING).astype(float)
        coord.step(sim, perception.belief_state, perception.uncertainty, risk_cone, static_risk)
        stats = sim.step()
        if stats["contained"] and containment_tick is None:
            containment_tick = sim.tick
            break

    final_stats = sim.get_stats()
    telem = coord.get_telemetry()
    return {
        "strategy": strategy,
        "burned_area_ha": final_stats["total_burned_ha"],
        "containment_time_min": (containment_tick or max_ticks) * config.DT_MINUTES,
        "contained": final_stats["contained"],
        "assets_protected_pct": final_stats["assets_protected_pct"],
        "firebreak_cells_cut": final_stats["firebreak_cells"],
        "unit_travel_distance_km": telem["total_distance_km"],
        "water_used_litres": telem["total_water_litres"],
    }


def run_benchmark(seed: int = config.RANDOM_SEED, max_ticks: int = 45,
                  ignition_pt: tuple[int, int] = (34, 24),
                  weather: dict | None = None) -> dict:
    """Compares baseline ('none', 'greedy') vs 'optimised_mas' under identical initial conditions."""
    world = load_processed_world()
    w = dict(config.DEFAULT_WEATHER if weather is None else weather)
    static_risk = predict_grid_risk(world, w)

    strategies = ["none", "greedy", "optimised_mas"]
    results = {}
    for strat in strategies:
        results[strat] = run_single_strategy(
            world, static_risk, strat, seed=seed, max_ticks=max_ticks,
            ignition_pt=ignition_pt, weather=w
        )

    base_ha = max(results["none"]["burned_area_ha"], 1.0)
    opt_ha = results["optimised_mas"]["burned_area_ha"]
    greedy_ha = max(results["greedy"]["burned_area_ha"], 1.0)

    summary = {
        "seed": seed,
        "grid": f"{config.GRID_ROWS}x{config.GRID_COLS} ({int(config.CELL_SIZE_M)}m/cell, {int(config.DT_MINUTES)}min/tick)",
        "ignition_cell": list(ignition_pt),
        "weather": w,
        "strategies": results,
        "improvements": {
            "burned_area_reduction_vs_none_pct": round(100.0 * (base_ha - opt_ha) / base_ha, 2),
            "burned_area_reduction_vs_greedy_pct": round(100.0 * (greedy_ha - opt_ha) / greedy_ha, 2),
            "hectares_saved_vs_none": round(base_ha - opt_ha, 1),
        },
    }
    out_path = config.DATA_PROCESSED_DIR / "benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
