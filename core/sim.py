import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
import config

# 8-neighbor Moore offsets: (dr, dc, distance_factor)
NEIGHBORS = [
    (-1,  0, 1.0),
    ( 1,  0, 1.0),
    ( 0, -1, 1.0),
    ( 0,  1, 1.0),
    (-1, -1, 1.4142),
    (-1,  1, 1.4142),
    ( 1, -1, 1.4142),
    ( 1,  1, 1.4142),
]


def compute_terrain_wind_field(elevation: np.ndarray, weather: dict) -> dict:
    """Mass-consistent terrain-deflected 60m AGL wind field.

    Models:
      - Ridge / crest speed-up (Venturi topographic acceleration)
      - Contour channeling & deflection around steep terrain slopes
      - Anabatic (upslope) / katabatic (downslope) thermal buoyancy
    """
    rows, cols = elevation.shape
    base_spd = float(weather.get("wind_speed_ms", 8.5))
    wind_rad = np.radians(float(weather.get("wind_dir_deg", 45.0)))
    temp_c = float(weather.get("temp_c", 31.0))

    # 0 deg = East (+dc), 90 deg = North (-dr)
    base_dr = -np.sin(wind_rad)
    base_dc = np.cos(wind_rad)

    dz_dr, dz_dc = np.gradient(elevation.astype(np.float32), config.CELL_SIZE_M)
    slope_mag = np.sqrt(dz_dr ** 2 + dz_dc ** 2) + 1e-6

    # Local elevation anomaly -> ridges accelerate wind, deep valleys slow & channel
    smooth_elev = gaussian_filter(elevation.astype(np.float32), sigma=3.5)
    ridge_anom = np.clip((elevation - smooth_elev) / 220.0, -0.6, 1.0)
    speedup = np.clip(1.0 + 0.48 * ridge_anom + 0.22 * np.clip(slope_mag, 0.0, 0.8), 0.45, 2.0)

    # Upslope alignment (positive when wind blows uphill)
    upslope_dot = (dz_dr * base_dr + dz_dc * base_dc) / slope_mag

    # Terrain deflection: project part of wind tangential to contours on steep flanks
    tan_dr = -dz_dc / slope_mag
    tan_dc = dz_dr / slope_mag
    # Choose tangent sign aligned with base wind
    sign = np.where((tan_dr * base_dr + tan_dc * base_dc) >= 0.0, 1.0, -1.0)
    tan_dr *= sign
    tan_dc *= sign

    deflect_w = np.clip(0.55 * np.tanh(slope_mag * 3.0) * (1.0 - np.abs(upslope_dot)), 0.0, 0.55)
    u_dc = (1.0 - deflect_w) * base_dc + deflect_w * tan_dc
    u_dr = (1.0 - deflect_w) * base_dr + deflect_w * tan_dr

    # Anabatic upslope thermal boost during hot daytime conditions
    thermal_gain = np.clip((temp_c - 22.0) / 18.0, -0.25, 0.55) * 0.28
    u_dr += thermal_gain * (dz_dr / (slope_mag + 0.15))
    u_dc += thermal_gain * (dz_dc / (slope_mag + 0.15))

    norm = np.sqrt(u_dr ** 2 + u_dc ** 2) + 1e-6
    u_dr /= norm
    u_dc /= norm

    local_speed = (base_spd * speedup).astype(np.float32)
    # Effective vertical component for 3D arrow pitch (following terrain + thermal lift)
    w_up = np.clip(upslope_dot * slope_mag * 0.9 + max(0.0, thermal_gain) * 0.4, -0.35, 0.75).astype(np.float32)

    # Convert back to meteorological math direction (0=E, 90=N)
    dir_deg = (np.degrees(np.arctan2(-u_dr, u_dc)) + 360.0) % 360.0

    # Downsampled stride-3 vector list for fast JSON / WebGL upload
    vectors = []
    stride = 2
    for r in range(1, rows - 1, stride):
        for c in range(1, cols - 1, stride):
            vectors.append([
                int(r),
                int(c),
                round(float(u_dr[r, c]), 3),
                round(float(u_dc[r, c]), 3),
                round(float(w_up[r, c]), 3),
                round(float(local_speed[r, c]), 2),
            ])

    return {
        "u_dr": u_dr.astype(np.float32),
        "u_dc": u_dc.astype(np.float32),
        "w_up": w_up,
        "speed_ms": local_speed,
        "dir_deg": dir_deg.astype(np.float32),
        "ridge_speedup": speedup.astype(np.float32),
        "vectors": vectors,
    }


def extract_perimeter_segments(mask: np.ndarray) -> list[list[float]]:
    """Extracts crisp boundary edge segments [[r0, c0, r1, c1], ...] for a boolean mask."""
    if not np.any(mask):
        return []
    m = mask.astype(bool)
    rows, cols = m.shape
    segs: list[list[float]] = []

    # Horizontal boundary edges (top/bottom of True cells)
    for r in range(rows):
        for c in range(cols):
            if not m[r, c]:
                continue
            if r == 0 or not m[r - 1, c]:
                segs.append([float(r), float(c), float(r), float(c + 1)])
            if r == rows - 1 or not m[r + 1, c]:
                segs.append([float(r + 1), float(c), float(r + 1), float(c + 1)])
            if c == 0 or not m[r, c - 1]:
                segs.append([float(r), float(c), float(r + 1), float(c)])
            if c == cols - 1 or not m[r, c + 1]:
                segs.append([float(r), float(c + 1), float(r + 1), float(c + 1)])
    return segs


def generate_viirs_hotspots(world: dict, weather: dict | None = None,
                            seed: int = 42, count: int = 5) -> list[dict]:
    """Generates physics-grounded VIIRS-like thermal anomaly hotspots on high-fuel slopes.

    Returns list of dicts with grid coords, lat/lon, FRP (MW), confidence, and brightness temp (K).
    """
    w = dict(config.DEFAULT_WEATHER if weather is None else weather)
    rng = np.random.default_rng(seed)
    elev = world["elevation"]
    fuel = world["fuel"]
    moisture = world["moisture"]
    slope = world.get("slope", np.zeros_like(elev))

    # Score cells by ignition favorability (dry high fuel, moderate-to-steep slope, away from water)
    score = (
        fuel * 1.8
        - moisture * 1.6
        + np.clip(slope / 40.0, 0.0, 1.0) * 0.7
        + (elev - elev.min()) / max(elev.max() - elev.min(), 1.0) * 0.5
    )
    eligible = (fuel > 0.35) & (world.get("water", np.zeros_like(fuel)) < 0.5)
    # Exclude extreme border
    border = np.zeros_like(eligible)
    border[8:-8, 8:-8] = True
    eligible &= border

    flat_scores = np.where(eligible, score, -999.0).ravel()
    top_idx = np.argsort(flat_scores)[-160:]
    anchor = int(rng.choice(top_idx))
    ar, ac = divmod(anchor, config.GRID_COLS)

    hotspots = []
    b = config.BBOX
    # Create a tight primary cluster + optional flank spot matching real VIIRS detections
    offsets = [(0, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (-1, 0), (1, -1)]
    rng.shuffle(offsets)
    for i in range(min(count, len(offsets))):
        dr, dc = offsets[i]
        rr = int(np.clip(ar + dr + rng.integers(-1, 2), 4, config.GRID_ROWS - 5))
        cc = int(np.clip(ac + dc + rng.integers(-1, 2), 4, config.GRID_COLS - 5))
        if world.get("water", np.zeros_like(fuel))[rr, cc] > 0.5:
            continue
        lat = b["lat_max"] - (rr / (config.GRID_ROWS - 1)) * (b["lat_max"] - b["lat_min"])
        lon = b["lon_min"] + (cc / (config.GRID_COLS - 1)) * (b["lon_max"] - b["lon_min"])
        frp = round(float(rng.uniform(18.0, 145.0) * (1.0 + 0.03 * w["wind_speed_ms"])), 1)
        bright_ti4 = round(float(rng.uniform(338.0, 367.0)), 1)
        hotspots.append({
            "r": rr,
            "c": cc,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "frp_mw": frp,
            "brightness_k": bright_ti4,
            "confidence": "high" if frp > 55 else "nominal",
            "sensor": "VIIRS_SNPP_SIM",
        })
    return hotspots


class FireSimulator:
    """Vectorized 64x64 (100 m, 10-min tick) Rothermel + Albini Ember Spotting CA Engine."""

    def __init__(self, world: dict, weather: dict | None = None, seed: int = config.RANDOM_SEED):
        self.world = world
        self.weather = dict(config.DEFAULT_WEATHER if weather is None else weather)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.rows = config.GRID_ROWS
        self.cols = config.GRID_COLS
        self.tick = 0

        self.elevation = world["elevation"].astype(np.float32)
        self.base_fuel = world["fuel"].astype(np.float32).copy()
        self.base_moisture = world["moisture"].astype(np.float32).copy()

        self.state = np.full((self.rows, self.cols), config.STATE_UNBURNED, dtype=np.int8)
        self.state[self.base_fuel <= 0.01] = config.STATE_NO_FUEL

        self.burn_intensity = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.ember_field = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.water_retardant = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.fireline_intensity_kwm = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.spot_events_total = 0
        self.max_spot_dist_m = 0.0

        # Precompute cached terrain-deflected wind field
        self._wind_cache_key = None
        self._wind_field = None
        self.get_wind_field()

    def get_wind_field(self, weather: dict | None = None) -> dict:
        w = self.weather if weather is None else weather
        key = (
            round(float(w.get("wind_speed_ms", 8.5)), 1),
            round(float(w.get("wind_dir_deg", 45.0)), 1),
            round(float(w.get("temp_c", 31.0)), 1),
        )
        if key == self._wind_cache_key and self._wind_field is not None:
            return self._wind_field
        wf = compute_terrain_wind_field(self.elevation, w)
        if weather is None or weather is self.weather:
            self._wind_cache_key = key
            self._wind_field = wf
        return wf

    def ignite(self, r: int, c: int, radius: int = 1):
        r0, r1 = max(0, r - radius), min(self.rows, r + radius + 1)
        c0, c1 = max(0, c - radius), min(self.cols, c + radius + 1)
        mask = self.state[r0:r1, c0:c1] == config.STATE_UNBURNED
        self.state[r0:r1, c0:c1][mask] = config.STATE_BURNING
        self.burn_intensity[r0:r1, c0:c1][mask] = 1.0
        self.ember_field[r0:r1, c0:c1][mask] = np.maximum(self.ember_field[r0:r1, c0:c1][mask], 0.85)

    def cut_firebreak(self, r: int, c: int, radius: int = 0) -> int:
        r0, r1 = max(0, r - radius), min(self.rows, r + radius + 1)
        c0, c1 = max(0, c - radius), min(self.cols, c + radius + 1)
        patch = self.state[r0:r1, c0:c1]
        eligible = (patch == config.STATE_UNBURNED)
        count = int(eligible.sum())
        patch[eligible] = config.STATE_FIREBREAK
        return count

    def drop_water(self, r: int, c: int, radius: int = 1, amount: float = 0.85) -> int:
        r0, r1 = max(0, r - radius), min(self.rows, r + radius + 1)
        c0, c1 = max(0, c - radius), min(self.cols, c + radius + 1)
        self.water_retardant[r0:r1, c0:c1] = np.clip(
            self.water_retardant[r0:r1, c0:c1] + amount, 0.0, 1.0
        )
        burning = self.state[r0:r1, c0:c1] == config.STATE_BURNING
        extinguished = int(burning.sum())
        self.burn_intensity[r0:r1, c0:c1][burning] -= 0.75
        self.ember_field[r0:r1, c0:c1] *= 0.35
        cooled = burning & (self.burn_intensity[r0:r1, c0:c1] <= 0.15)
        self.state[r0:r1, c0:c1][cooled] = config.STATE_UNBURNED
        self.burn_intensity[r0:r1, c0:c1][cooled] = 0.0
        return extinguished

    def _compute_spread_step(self, state: np.ndarray, water_ret: np.ndarray,
                             weather: dict, rng: np.random.Generator,
                             use_terrain_wind: bool = True) -> tuple[np.ndarray, np.ndarray]:
        burning = (state == config.STATE_BURNING)
        unburned = (state == config.STATE_UNBURNED)
        if not np.any(burning) or not np.any(unburned):
            z = np.zeros_like(unburned)
            return z, np.zeros((self.rows, self.cols), dtype=np.float32)

        if use_terrain_wind:
            wf = self.get_wind_field(weather)
            w_dr_map = wf["u_dr"]
            w_dc_map = wf["u_dc"]
            w_spd_map = wf["speed_ms"]
        else:
            wind_speed = float(weather.get("wind_speed_ms", 8.0))
            wind_rad = np.radians(float(weather.get("wind_dir_deg", 45.0)))
            w_dr_map = -np.sin(wind_rad)
            w_dc_map = np.cos(wind_rad)
            w_spd_map = wind_speed

        temp_factor = np.clip(1.0 + 0.025 * (float(weather.get("temp_c", 30.0)) - 25.0), 0.5, 1.85)
        hum_factor = np.clip(1.35 - 0.012 * float(weather.get("humidity_pct", 30.0)), 0.35, 1.45)
        eff_moisture = np.clip(self.base_moisture + 0.72 * water_ret, 0.0, 0.98)
        p_base = 0.23 * temp_factor * hum_factor * self.base_fuel * (1.0 - 0.85 * eff_moisture)

        # Accumulate non-ignition probability across all 8 burning neighbors
        prob_stay_unburned = np.ones((self.rows, self.cols), dtype=np.float32)

        for dr, dc, dist_f in NEIGHBORS:
            src_r0, src_r1 = max(0, -dr), self.rows - max(0, dr)
            src_c0, src_c1 = max(0, -dc), self.cols - max(0, dc)
            dst_r0, dst_r1 = max(0, dr), self.rows - max(0, -dr)
            dst_c0, dst_c1 = max(0, dc), self.cols - max(0, -dc)

            src_burning = burning[src_r0:src_r1, src_c0:src_c1]
            if not np.any(src_burning):
                continue

            # Slope effect: uphill from src -> dst accelerates spread (Rothermel phi_s proxy)
            d_elev = self.elevation[dst_r0:dst_r1, dst_c0:dst_c1] - self.elevation[src_r0:src_r1, src_c0:src_c1]
            slope_angle = np.arctan(d_elev / (config.CELL_SIZE_M * dist_f))
            p_slope = np.exp(2.3 * slope_angle)

            if use_terrain_wind:
                w_dr_s = w_dr_map[src_r0:src_r1, src_c0:src_c1]
                w_dc_s = w_dc_map[src_r0:src_r1, src_c0:src_c1]
                w_spd_s = w_spd_map[src_r0:src_r1, src_c0:src_c1]
            else:
                w_dr_s, w_dc_s, w_spd_s = w_dr_map, w_dc_map, w_spd_map

            cos_theta = (dr * w_dr_s + dc * w_dc_s) / dist_f
            p_wind = np.exp(0.055 * w_spd_s) * np.exp(0.115 * w_spd_s * (cos_theta - 1.0))

            p_cell = np.clip(p_base[dst_r0:dst_r1, dst_c0:dst_c1] * p_slope * p_wind / dist_f, 0.0, 0.95)
            p_active = np.where(src_burning, p_cell, 0.0)
            prob_stay_unburned[dst_r0:dst_r1, dst_c0:dst_c1] *= (1.0 - p_active)

        p_surface = (1.0 - prob_stay_unburned)
        newly_ignited = (rng.random((self.rows, self.cols)) < (p_surface * unburned))

        # Albini-inspired ballistic ember spotting when wind is strong enough (> 4.5 m/s)
        ember_dep = np.zeros((self.rows, self.cols), dtype=np.float32)
        base_wind = float(weather.get("wind_speed_ms", 8.5))
        if use_terrain_wind and base_wind >= 4.5:
            burn_r, burn_c = np.nonzero(burning)
            n_burn = burn_r.size
            if n_burn > 0:
                max_emitters = min(n_burn, 28)
                pick = rng.choice(n_burn, size=max_emitters, replace=False) if n_burn > max_emitters else np.arange(n_burn)
                sr_arr = burn_r[pick]
                sc_arr = burn_c[pick]
                ls_arr = w_spd_map[sr_arr, sc_arr]
                dr_u = w_dr_map[sr_arr, sc_arr]
                dc_u = w_dc_map[sr_arr, sc_arr]
                dry_boost = float(np.clip(1.3 - 0.014 * float(weather.get("humidity_pct", 30.0)), 0.25, 1.3))
                spot_prob = float(np.clip(0.012 * (base_wind - 3.5) * dry_boost, 0.0, 0.22))

                dist_cells = np.clip(rng.gamma(2.2, 0.32 * ls_arr / 3.0), 1.5, 9.0)
                lat_jitter = rng.normal(0.0, 0.35 + 0.14 * dist_cells)
                tr_arr = np.rint(sr_arr + dr_u * dist_cells - dc_u * lat_jitter).astype(np.int32)
                tc_arr = np.rint(sc_arr + dc_u * dist_cells + dr_u * lat_jitter).astype(np.int32)
                valid = (tr_arr >= 0) & (tr_arr < self.rows) & (tc_arr >= 0) & (tc_arr < self.cols)
                if np.any(valid):
                    sr_v, sc_v = sr_arr[valid], sc_arr[valid]
                    tr_v, tc_v = tr_arr[valid], tc_arr[valid]
                    dep_v = np.clip(0.28 + 0.04 * ls_arr[valid], 0.2, 0.95).astype(np.float32)
                    np.maximum.at(ember_dep, (tr_v, tc_v), dep_v)
                    receptivity = self.base_fuel[tr_v, tc_v] * (1.0 - 0.85 * eff_moisture[tr_v, tc_v])
                    hit = (state[tr_v, tc_v] == config.STATE_UNBURNED) & (rng.random(tr_v.size) < (spot_prob * receptivity))
                    if np.any(hit):
                        newly_ignited[tr_v[hit], tc_v[hit]] = True
                        d_m = np.hypot(tr_v[hit] - sr_v[hit], tc_v[hit] - sc_v[hit]) * config.CELL_SIZE_M
                        self.spot_events_total += int(hit.sum())
                        self.max_spot_dist_m = max(self.max_spot_dist_m, float(d_m.max()))

        return newly_ignited, ember_dep

    def step(self) -> dict:
        self.tick += 1
        newly_ignited, ember_dep = self._compute_spread_step(
            self.state, self.water_retardant, self.weather, self.rng, use_terrain_wind=True
        )

        # Decay existing burning cells (burn duration ~ 30-50 min depending on fuel)
        burning_mask = self.state == config.STATE_BURNING
        decay = 0.24 / np.clip(self.base_fuel + 0.35, 0.4, 1.35)
        self.burn_intensity[burning_mask] -= decay[burning_mask]
        burned_out = burning_mask & (self.burn_intensity <= 0.0)
        self.state[burned_out] = config.STATE_BURNED
        self.burn_intensity[burned_out] = 0.0

        # Apply new ignitions
        self.state[newly_ignited] = config.STATE_BURNING
        self.burn_intensity[newly_ignited] = 1.0

        # Update glowing ember deposition & Byram fireline intensity (kW/m proxy)
        self.ember_field = np.clip(
            np.maximum(self.ember_field * 0.86, ember_dep), 0.0, 1.0
        )
        self.ember_field[self.state == config.STATE_BURNING] = np.maximum(
            self.ember_field[self.state == config.STATE_BURNING],
            self.burn_intensity[self.state == config.STATE_BURNING],
        )

        wf = self.get_wind_field()
        # Byram fireline intensity proxy: I = H * w * R (scaled into realistic 200 - 18,000 kW/m)
        self.fireline_intensity_kwm = (
            self.burn_intensity
            * self.base_fuel
            * (1.0 - 0.65 * self.base_moisture)
            * (450.0 + 380.0 * wf["speed_ms"])
        ).astype(np.float32)

        # Water retardant gradually evaporates each 10-min tick
        self.water_retardant = np.clip(self.water_retardant - 0.06, 0.0, 1.0)

        return self.get_stats()

    def predict_future_cone(self, horizon_ticks: int = 6, runs: int = 10) -> np.ndarray:
        """Monte Carlo lookahead (default 6 ticks = 60 min) with wind-angle jitter."""
        if not np.any(self.state == config.STATE_BURNING):
            return np.zeros((self.rows, self.cols), dtype=np.float32)

        hit_counts = np.zeros((self.rows, self.cols), dtype=np.float32)
        base_dir = float(self.weather.get("wind_dir_deg", 45.0))
        base_spd = float(self.weather.get("wind_speed_ms", 8.0))

        for i in range(runs):
            sim_rng = np.random.default_rng(self.seed + self.tick * 31 + i)
            st = self.state.copy()
            wr = self.water_retardant.copy()
            w = dict(self.weather)
            w["wind_dir_deg"] = base_dir + float(sim_rng.normal(0.0, 12.0))
            w["wind_speed_ms"] = max(0.5, base_spd + float(sim_rng.normal(0.0, 1.2)))
            for _ in range(horizon_ticks):
                ign, _ = self._compute_spread_step(st, wr, w, sim_rng, use_terrain_wind=False)
                st[ign] = config.STATE_BURNING
                wr = np.clip(wr - 0.06, 0.0, 1.0)
            hit_counts += ((st == config.STATE_BURNING) | (st == config.STATE_BURNED)).astype(np.float32)

        return (hit_counts / float(runs)).astype(np.float32)

    def get_stats(self) -> dict:
        burning = int((self.state == config.STATE_BURNING).sum())
        burned = int((self.state == config.STATE_BURNED).sum())
        firebreaks = int((self.state == config.STATE_FIREBREAK).sum())
        total_affected_ha = float(burning + burned)  # 100m x 100m = 1.0 ha/cell
        high_val_mask = self.world["asset_value"] >= 50.0
        total_assets = max(int(high_val_mask.sum()), 1)
        damaged_assets = int((high_val_mask & ((self.state == config.STATE_BURNING) | (self.state == config.STATE_BURNED))).sum())
        max_int = float(self.fireline_intensity_kwm.max()) if burning > 0 else 0.0
        return {
            "tick": self.tick,
            "elapsed_min": self.tick * config.DT_MINUTES,
            "active_burning_cells": burning,
            "burned_out_cells": burned,
            "total_burned_ha": total_affected_ha,
            "firebreak_cells": firebreaks,
            "assets_protected_pct": round(100.0 * (1.0 - damaged_assets / total_assets), 2),
            "contained": burning == 0,
            "spot_events": int(self.spot_events_total),
            "max_spot_dist_m": round(float(self.max_spot_dist_m), 0),
            "max_intensity_kwm": round(max_int, 0),
        }


def run_ember_analysis(
    world: dict,
    hotspots: list[dict],
    weather: dict | None = None,
    seed: int = 42,
    runs: int = 12,
    horizon_ticks: int = 18,
    viewing_area: dict | None = None,
) -> dict:
    """Runs an ensemble Ember Spread Model forecast with terrain-deflected wind & spotting.

    Outputs:
      - emberspread: normalized 64x64 ember arrival / peak radiant intensity probability grid
      - ember_markers: sparse 3D glowing pillar coords [[r, c, prob, intensity_norm], ...]
      - fireperim_0: initial hotspot perimeter segments (T+0 min)
      - fireperim_1: 60-min contour segments (T+60 min, p >= 0.35)
      - fireperim_2: 120-min / full-horizon contour segments (T+180 min, p >= 0.25)
      - wind_vectors: 60m AGL terrain-deflected vector list
      - metrics: rich operational KPI summary
    """
    w = dict(config.DEFAULT_WEATHER if weather is None else weather)
    R, C = config.GRID_ROWS, config.GRID_COLS

    if not hotspots:
        hotspots = generate_viirs_hotspots(world, weather=w, seed=seed, count=5)

    # Initial ignition mask
    init_mask = np.zeros((R, C), dtype=bool)
    for hs in hotspots:
        rr = int(np.clip(hs["r"], 0, R - 1))
        cc = int(np.clip(hs["c"], 0, C - 1))
        init_mask[max(0, rr - 1):min(R, rr + 2), max(0, cc - 1):min(C, cc + 2)] = True
    init_mask &= (world["fuel"] > 0.01)

    t1_hits = np.zeros((R, C), dtype=np.float32)
    t2_hits = np.zeros((R, C), dtype=np.float32)
    ember_accum = np.zeros((R, C), dtype=np.float32)
    peak_intensity = 0.0
    max_spot_m = 0.0
    total_spots = 0

    t1_tick = max(1, horizon_ticks // 3)
    t2_tick = horizon_ticks

    wf = compute_terrain_wind_field(world["elevation"], w)
    base_dir = float(w.get("wind_dir_deg", 45.0))
    base_spd = float(w.get("wind_speed_ms", 8.5))

    for i in range(runs):
        sim_w = dict(w)
        ens_rng = np.random.default_rng(seed + i * 97)
        sim_w["wind_dir_deg"] = base_dir + float(ens_rng.normal(0.0, 9.0))
        sim_w["wind_speed_ms"] = max(1.0, base_spd + float(ens_rng.normal(0.0, 1.3)))
        sim = FireSimulator(world, weather=sim_w, seed=seed + i * 97)
        for hs in hotspots:
            sim.ignite(int(hs["r"]), int(hs["c"]), radius=1)
        for t in range(1, t2_tick + 1):
            sim.step()
            ember_accum = np.maximum(ember_accum, sim.ember_field * (1.0 - 0.35 * (t / (t2_tick + 1))))
            pi = float(sim.fireline_intensity_kwm.max())
            if pi > peak_intensity:
                peak_intensity = pi
            if t == t1_tick:
                t1_hits += ((sim.state == config.STATE_BURNING) | (sim.state == config.STATE_BURNED)).astype(np.float32)
        t2_hits += ((sim.state == config.STATE_BURNING) | (sim.state == config.STATE_BURNED)).astype(np.float32)
        total_spots += sim.spot_events_total
        if sim.max_spot_dist_m > max_spot_m:
            max_spot_m = sim.max_spot_dist_m

    p1 = (t1_hits / float(runs)).astype(np.float32)
    p2 = (t2_hits / float(runs)).astype(np.float32)

    # Combine burn arrival probability with ember deposition for glowing 3D visual ramp
    emberspread = np.clip(0.68 * p2 + 0.42 * ember_accum, 0.0, 1.0)
    # Apply slight spatial smoothing for organic fire plume contours
    emberspread = np.clip(gaussian_filter(emberspread, sigma=0.75), 0.0, 1.0)

    # Optional viewing area crop boost metadata
    if viewing_area:
        r0, r1 = int(viewing_area.get("r0", 0)), int(viewing_area.get("r1", R - 1))
        c0, c1 = int(viewing_area.get("c0", 0)), int(viewing_area.get("c1", C - 1))
        mask_va = np.zeros((R, C), dtype=bool)
        mask_va[max(0, r0):min(R, r1 + 1), max(0, c0):min(C, c1 + 1)] = True
        emberspread *= np.where(mask_va, 1.0, 0.25)

    # Smooth perimeter masks
    perim0_mask = init_mask
    perim1_mask = binary_dilation(p1 >= 0.35, iterations=1) & (p1 >= 0.20)
    perim2_mask = binary_dilation(p2 >= 0.25, iterations=1) & (p2 >= 0.14)

    # Build sparse glowing 3D marker list (bright yellow core -> orange -> red outer spread)
    markers = []
    for r in range(R):
        for c in range(C):
            val = float(emberspread[r, c])
            if val >= 0.14:
                core = float(np.clip(0.65 * p1[r, c] + 0.35 * (1.0 if init_mask[r, c] else 0.0), 0.0, 1.0))
                markers.append([r, c, round(val, 3), round(core, 3)])

    burned_t1_ha = float((p1 >= 0.35).sum())
    burned_t2_ha = float((p2 >= 0.25).sum())
    burned_prob_ha = float(p2.sum())
    high_val_mask = world["asset_value"] >= 50.0
    assets_risk_ha = float((high_val_mask & (p2 >= 0.25)).sum())
    ros_m_min = (np.sqrt(max(burned_t2_ha - float(init_mask.sum()), 0.0) * 10000.0 / np.pi)) / max(t2_tick * config.DT_MINUTES, 1.0)
    avg_wind = float(wf["speed_ms"].mean())
    max_wind = float(wf["speed_ms"].max())

    # Deterministic progression curve for the Metrics modal SVG chart
    area_curve = []
    for step_i in range(7):
        frac = step_i / 6.0
        est_ha = float(init_mask.sum()) + (burned_t2_ha - float(init_mask.sum())) * (frac ** 1.18)
        area_curve.append({
            "t_min": int(round(frac * t2_tick * config.DT_MINUTES)),
            "area_ha": round(max(est_ha, 0.0), 1),
        })

    metrics = {
        "total_area_ha": round(burned_t2_ha, 1),
        "total_area_acres": round(burned_t2_ha * 2.47105, 1),
        "expected_burned_ha": round(burned_prob_ha, 1),
        "area_60m_ha": round(burned_t1_ha, 1),
        "initial_area_ha": round(float(init_mask.sum()), 1),
        "hotspot_count": len(hotspots),
        "peak_intensity_kwm": round(peak_intensity, 0),
        "max_spot_dist_m": round(max_spot_m, 0),
        "avg_spot_events_per_run": round(total_spots / max(runs, 1), 1),
        "rate_of_spread_m_min": round(float(ros_m_min), 2),
        "assets_at_risk_ha": round(assets_risk_ha, 1),
        "avg_wind_ms": round(avg_wind, 2),
        "max_ridge_wind_ms": round(max_wind, 2),
        "wind_dir_deg": round(base_dir, 1),
        "temp_c": round(float(w["temp_c"]), 1),
        "humidity_pct": round(float(w["humidity_pct"]), 1),
        "ensemble_runs": runs,
        "horizon_min": int(t2_tick * config.DT_MINUTES),
        "containment_difficulty": (
            "Extreme" if peak_intensity > 6000 or max_spot_m > 500
            else "High" if peak_intensity > 3000 or burned_t2_ha > 120
            else "Moderate"
        ),
        "area_curve": area_curve,
    }

    return {
        "emberspread": np.round(emberspread, 3).tolist(),
        "ember_markers": markers,
        "fireperim_0": extract_perimeter_segments(perim0_mask),
        "fireperim_1": extract_perimeter_segments(perim1_mask),
        "fireperim_2": extract_perimeter_segments(perim2_mask),
        "wind_vectors": wf["vectors"],
        "hotspots": hotspots,
        "metrics": metrics,
        "weather": w,
    }
