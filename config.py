from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
UI_DIR = BASE_DIR / "ui"

# Official Mission 01 Spatial & Temporal Constraints
GRID_ROWS = 64
GRID_COLS = 64
CELL_SIZE_M = 100.0          # 100 m x 100 m = 1.0 hectare per cell (4,096 ha total)
DT_MINUTES = 10.0            # 10 minutes per simulation tick
RANDOM_SEED = 42             # Identical initial conditions for baseline vs optimised

# Default Nilgiris / Ooty Study Bounding Box (6.4 km x 6.4 km)
BBOX = {
    "lat_min": 11.380,
    "lat_max": 11.438,
    "lon_min": 76.665,
    "lon_max": 76.723,
}

# Dynamic Environmental & Twist Controls
DEFAULT_WEATHER = {
    "temp_c": 31.0,
    "humidity_pct": 28.0,
    "wind_speed_ms": 8.5,
    "wind_dir_deg": 45.0,    # 0=East, 90=North, 180=West, 270=South
    "fog_level": 0.0,        # 0.0 (clear) -> 1.0 (severe visibility loss)
}

# Firefighting Unit Operational Constraints
AGENT_SPECS = {
    "drone":  {"count": 2, "speed": 4.0, "capacity": 120.0, "cooldown": 1, "range": 10, "max_slope_deg": 90.0},
    "crew":   {"count": 3, "speed": 1.4, "capacity": 18.0,  "cooldown": 2, "range": 1,  "max_slope_deg": 38.0},
    "tanker": {"count": 2, "speed": 2.6, "capacity": 12.0,  "cooldown": 3, "range": 2,  "max_slope_deg": 90.0},
}

# Cell State Encoding
STATE_NO_FUEL = 0
STATE_UNBURNED = 1
STATE_BURNING = 2
STATE_BURNED = 3
STATE_FIREBREAK = 4
