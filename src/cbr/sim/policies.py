"""Rule-based policies. Every policy implements ``act(obs, mask) -> int``."""
from __future__ import annotations

import numpy as np


class NoOpPolicy:
    """Never moves the truck."""

    def act(self, obs, mask) -> int:
        return 0


class RandomPolicy:
    """Uniform over valid actions."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, mask) -> int:
        return int(self.rng.choice(np.flatnonzero(mask)))


class GreedyPolicy:
    """Moves bikes from projected-surplus zones to projected-deficit zones.

    ``projected_z = fill_z + next_hour_net_z`` (obs[0:20] + obs[60:80]); the imbalance in bikes is
    ``(projected - target_fill) * zone_cap``.
    """

    def __init__(self, zone_cap: np.ndarray, target_fill: float = 0.5, min_imbalance_bikes: float = 10,
                 bikes_per_action: int = 20, truck_capacity: int = 40):
        self.zc, self.target, self.min_imb = np.asarray(zone_cap, dtype=float), target_fill, min_imbalance_bikes
        self.per_action, self.truck_cap, self.Z = bikes_per_action, truck_capacity, len(zone_cap)

    def act(self, obs, mask) -> int:
        Z = self.Z
        imb = (obs[0:Z] + obs[60:60 + Z] - self.target) * self.zc
        load = obs[120] * self.truck_cap

        def dropoff():
            ok = mask[Z + 1:]
            if ok.any():
                z = int(np.argmin(np.where(ok, imb, np.inf)))
                if imb[z] <= -self.min_imb:
                    return Z + 1 + z
            return None

        def pickup():
            ok = mask[1:Z + 1]
            if ok.any():
                z = int(np.argmax(np.where(ok, imb, -np.inf)))
                if imb[z] >= self.min_imb:
                    return 1 + z
            return None

        order = (dropoff, pickup) if load >= self.per_action else (pickup, dropoff)
        for f in order:
            a = f()
            if a is not None:
                return a
        return 0
