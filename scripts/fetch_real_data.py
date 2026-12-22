import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


def fetch_real_weather(start_date: str = "2024-02-01", end_date: str = "2024-05-15"):
    """Fetch real hourly weather from Open-Meteo Historical Archive API (no API key)."""
    lat = (config.BBOX["lat_min"] + config.BBOX["lat_max"]) / 2.0
    lon = (config.BBOX["lon_min"] + config.BBOX["lon_max"]) / 2.0
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_date}&end_date={end_date}"
        "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,"
        "wind_direction_10m,precipitation,soil_moisture_0_to_7cm"
        "&wind_speed_unit=ms"
    )
    print(f"[1/3] Fetching real weather from Open-Meteo ({lat:.3f}, {lon:.3f})...")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    out_path = config.DATA_RAW_DIR / "weather_real.csv"
    df.to_csv(out_path, index=False)
    print(f"      Saved {len(df)} hourly records -> {out_path}")


def fetch_real_elevation():
    """Fetch real 64x64 elevation grid via Open-Meteo Elevation API (batched 100 pts/req)."""
    print("[2/3] Fetching real 64x64 elevation grid...")
    lats = np.linspace(config.BBOX["lat_max"], config.BBOX["lat_min"], config.GRID_ROWS)
    lons = np.linspace(config.BBOX["lon_min"], config.BBOX["lon_max"], config.GRID_COLS)
    grid_lat, grid_lon = np.meshgrid(lats, lons, indexing="ij")
    flat_lat, flat_lon = grid_lat.ravel(), grid_lon.ravel()

    elevations = []
    batch_size = 100
    for i in range(0, len(flat_lat), batch_size):
        lat_str = ",".join(f"{x:.5f}" for x in flat_lat[i:i + batch_size])
        lon_str = ",".join(f"{x:.5f}" for x in flat_lon[i:i + batch_size])
        url = f"https://api.open-meteo.com/v1/elevation?latitude={lat_str}&longitude={lon_str}"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        elevations.extend(r.json()["elevation"])
        time.sleep(0.05)

    elev_grid = np.array(elevations, dtype=np.float32).reshape(config.GRID_ROWS, config.GRID_COLS)
    out_path = config.DATA_RAW_DIR / "elevation_real.npy"
    np.save(out_path, elev_grid)
    print(f"      Saved elevation grid {elev_grid.shape} (min={elev_grid.min():.1f}m, max={elev_grid.max():.1f}m)")


def fetch_real_osm_vectors():
    """Fetch real roads, waterways, and settlements from OpenStreetMap Overpass API."""
    print("[3/3] Fetching real OSM roads, waterways & settlements...")
    b = config.BBOX
    query = f"""
    [out:json][timeout:30];
    (
      way["highway"]({b['lat_min']},{b['lon_min']},{b['lat_max']},{b['lon_max']});
      way["waterway"]({b['lat_min']},{b['lon_min']},{b['lat_max']},{b['lon_max']});
      node["place"~"village|town|hamlet|suburb"]({b['lat_min']},{b['lon_min']},{b['lat_max']},{b['lon_max']});
    );
    out body;
    >;
    out skel qt;
    """
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": query}, timeout=45)
    r.raise_for_status()
    out_path = config.DATA_RAW_DIR / "osm_vectors_real.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(r.json(), f)
    print(f"      Saved OSM vectors -> {out_path}")


if __name__ == "__main__":
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    fetch_real_weather()
    fetch_real_elevation()
    fetch_real_osm_vectors()
    print("\nReal Nilgiris raw datasets downloaded. Core system can now run 100% offline.")
