import numpy as np
import config


class PerceptionGrid:
    """Separates ground-truth fire state from agent belief state (handles 12th-hour fog twist)."""

    def __init__(self):
        self.rows = config.GRID_ROWS
        self.cols = config.GRID_COLS
        self.belief_state = np.full((self.rows, self.cols), config.STATE_UNBURNED, dtype=np.int8)
        self.uncertainty = np.zeros((self.rows, self.cols), dtype=np.float32)

    def update(self, true_state: np.ndarray, fog_level: float, drone_positions: list[tuple[int, int, int]]):
        fog = float(np.clip(fog_level, 0.0, 1.0))
        if fog <= 0.05:
            self.belief_state = true_state.copy()
            self.uncertainty.fill(0.0)
            return

        # Under fog, global visibility degrades -> uncertainty rises each tick
        self.uncertainty = np.clip(self.uncertainty + 0.08 * fog, 0.0, 1.0)

        # Ground sensors still observe a fraction of cells stochastically
        visible_mask = np.random.default_rng(int(true_state.sum()) + 7).random((self.rows, self.cols)) > fog
        self.belief_state[visible_mask] = true_state[visible_mask]
        self.uncertainty[visible_mask] = 0.0

        # Recon drones cut through fog within their local sensor radius
        yy, xx = np.mgrid[0:self.rows, 0:self.cols]
        for (dr, dc, radius) in drone_positions:
            eff_radius = max(3, int(round(radius * (1.0 - 0.35 * fog))))
            scan_mask = ((yy - dr) ** 2 + (xx - dc) ** 2) <= (eff_radius ** 2)
            self.belief_state[scan_mask] = true_state[scan_mask]
            self.uncertainty[scan_mask] = 0.0
