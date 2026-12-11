"""Several trucks in one environment (evaluation only)."""
from __future__ import annotations

import numpy as np

from cbr.sim.env import RebalancingEnv
from cbr.sim.truck import apply_truck_action, decode


def run_episode_multi(policy, env: RebalancingEnv, n_trucks: int, options: dict | None = None) -> dict:
    """Run one day with ``n_trucks`` trucks sharing the same stations and return ``env.episode_metrics()``.

    Truck t starts at zone round((t+1)*Z/(n+1)). Each step the trucks act in order; each sees its own
    zone and load, and zones already targeted in this step are masked. Trips are processed after all acted.
    """
    options = dict(options or {})
    env.reset(options=options)
    Z = env.Z
    zones = [int(round((t + 1) * Z / (n_trucks + 1))) % Z for t in range(n_trucks)]
    loads = [0] * n_trucks
    terminated = False
    while not terminated:
        targeted, km, moved = set(), 0.0, 0
        for t in range(n_trucks):
            obs = env.obs_for(zones[t], loads[t])
            mask = env.mask_for(zones[t], loads[t]).copy()
            for z in targeted:  # zones already chosen by another truck this step
                mask[1 + z] = mask[1 + Z + z] = False
            a = int(policy.act(obs, mask))
            if a != 0:
                targeted.add(decode(a, Z)[1])
                env.actions_taken += 1
            zones[t], loads[t], k_, m_ = apply_truck_action(a, env.bikes, zones[t], loads[t], env.static, env.sim)
            km, moved = km + k_, moved + m_
        env.history["truck_zone"].append(list(zones))
        _, terminated = env.advance(km, moved)
    m = env.episode_metrics()
    env.truck_load = sum(loads)  # for the conservation check: bikes still on trucks
    return m
