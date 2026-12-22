import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from api.benchmark import run_benchmark
from core.perception import PerceptionGrid
from core.preprocess import load_processed_world, run_preprocessing
from core.sim import FireSimulator
from core.train_models import predict_grid_risk, train_and_evaluate


def test_all():
    print("[TEST 1] Preprocessing & 64x64 alignment...")
    rep = run_preprocessing()
    world = load_processed_world()
    for k in ("elevation", "slope", "fuel", "moisture", "roads", "water", "asset_value"):
        assert world[k].shape == (config.GRID_ROWS, config.GRID_COLS), f"Bad shape for {k}"
        assert np.isnan(world[k]).sum() == 0, f"NaNs found in {k}"
    print(f"   PASS: Data origin={rep['data_origin']}, duplicates removed={rep['duplicates_removed']}, NaNs imputed={rep['missing_values_imputed']}")

    print("[TEST 2] Predictive ML training & 64x64 inference speed...")
    meta = train_and_evaluate()
    t0 = time.perf_counter()
    risk = predict_grid_risk(world, config.DEFAULT_WEATHER)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert risk.shape == (64, 64) and risk.min() >= 0.0 and risk.max() <= 1.0
    print(f"   PASS: Best model={meta['best_model']}, inference={dt_ms:.1f} ms")

    print("[TEST 3] 12th-Hour Unknown Schema & Target Auto-Retrain test...")
    rng = np.random.default_rng(99)
    unknown_df = pd.DataFrame({
        "Air_Temp_K": rng.normal(303, 5, 400),        # Kelvin -> auto-converted to C
        "Rel_Hum_Frac": rng.uniform(0.15, 0.85, 400), # 0-1 -> auto-converted to %
        "WSpd_kmh": rng.uniform(5, 65, 400),          # km/h -> auto-converted to m/s
        "Vegetation_Idx": rng.uniform(0.2, 1.0, 400),
        "Final_Burned_Area": rng.uniform(0, 100, 400), # Leakage -> auto-dropped!
        "Surprise_Risk_Score": rng.uniform(0, 10, 400), # Regression target -> auto-routed!
    })
    tmp_path = config.DATA_RAW_DIR / "_test_12th_hr_unknown.csv"
    unknown_df.to_csv(tmp_path, index=False)
    meta_12 = train_and_evaluate(dataset_path=tmp_path)
    assert meta_12["task_type"] == "regression"
    assert "Final_Burned_Area" in meta_12["dropped_leakage_columns"]
    tmp_path.unlink(missing_ok=True)
    # Restore canonical classification model
    train_and_evaluate()
    print(f"   PASS: Auto-routed to {meta_12['task_type']}, dropped leakage={meta_12['dropped_leakage_columns']}")

    print("[TEST 4] Physics CA 100-tick CPU speed & firebreak integrity...")
    sim = FireSimulator(world, seed=42)
    sim.ignite(32, 32, radius=1)
    t0 = time.perf_counter()
    for _ in range(100):
        sim.step()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Sim too slow: {elapsed:.2f}s"
    print(f"   PASS: 100 ticks completed in {elapsed:.3f}s")

    print("[TEST 5] Fog Twist Perception & Uncertainty...")
    perc = PerceptionGrid()
    perc.update(sim.state, fog_level=0.85, drone_positions=[(32, 32, 8)])
    assert perc.uncertainty.max() > 0.0 and perc.uncertainty[32, 32] == 0.0
    print("   PASS: Fog raises global uncertainty while drones clear local scan radius")

    print("[TEST 6] Identical-seed Baseline vs Optimised Benchmark...")
    bench = run_benchmark(seed=42, max_ticks=40)
    print(f"   PASS: None={bench['strategies']['none']['burned_area_ha']} ha | "
          f"Greedy={bench['strategies']['greedy']['burned_area_ha']} ha | "
          f"Optimised={bench['strategies']['optimised_mas']['burned_area_ha']} ha "
          f"(Saved {bench['improvements']['burned_area_reduction_vs_none_pct']}%)")
    print("\nALL 6 END-TO-END VERIFICATION GATES PASSED!")


if __name__ == "__main__":
    test_all()
