"""Load trained agents as policy objects with ``act(obs, mask)``."""
from __future__ import annotations

import keras
import numpy as np

from cbr.rl.dqn import DQNPolicy
from cbr.rl.reinforce import PolicyNet
from cbr.rl.tabular_q import TabularPolicy
from cbr.sim.policies import GreedyPolicy, NoOpPolicy, RandomPolicy


def load_policy(kind: str, source: str, seed: int, cfg: dict, zone_cap: np.ndarray):
    """kind: noop | random | greedy | tabular | dqn | reinforce."""
    base = cfg["paths"]["artifacts"] / "models"
    if kind == "noop":
        return NoOpPolicy()
    if kind == "random":
        return RandomPolicy(seed)
    if kind == "greedy":
        g, s = cfg["greedy"], cfg["sim"]
        return GreedyPolicy(zone_cap, g["target_fill"], g["min_imbalance_bikes"], s["bikes_per_action"], s["truck_capacity"])
    if kind == "tabular":
        return TabularPolicy(np.load(base / "tabular" / f"{source}_seed{seed}" / "Q.npy"), cfg["greedy"]["target_fill"])
    if kind == "dqn":
        return DQNPolicy(keras.models.load_model(base / "dqn" / f"{source}_seed{seed}" / "best.keras"))
    if kind == "reinforce":
        return PolicyNet(keras.models.load_model(base / "reinforce" / f"{source}_seed{seed}" / "best.keras"))
    raise ValueError(kind)
