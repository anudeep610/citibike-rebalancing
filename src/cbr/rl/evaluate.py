"""Policy evaluation on whole days (greedy actions, fixed initial fill and start zone)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbr.config import load_config
from cbr.sim.env import RebalancingEnv
from cbr.sim.multi import run_episode_multi


def flatten_metrics(m: dict) -> dict:
    """Turn the per-zone arrays of ``episode_metrics`` into columns zone_attempts_0 ... zone_lost_noop_19."""
    out = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray):
            out.update({f"{k}_{z}": int(x) for z, x in enumerate(v)})
        else:
            out[k] = v
    return out


def evaluate_policy(policy, split: str, forecast_source: str, init_fill: float | None = None, n_trucks: int = 1,
                    start_zone: int | None = None, dates: list[str] | None = None, cfg: dict | None = None,
                    env: RebalancingEnv | None = None, seed: int = 0) -> pd.DataFrame:
    """Run ``policy`` for every date of ``split`` (or ``dates``) and return one row per date.

    Args:
        policy: object with ``act(obs, mask) -> int``.
        split / forecast_source: see ``RebalancingEnv``.
        init_fill: initial fill of every station (default ``sim.init_fill_eval``).
        start_zone: truck start zone (default ``sim.eval_start_zone``); ignored for several trucks.
    Returns DataFrame with all episode metrics (``episode_metrics``) plus per-zone columns.
    """
    cfg = cfg or load_config()
    env = env or RebalancingEnv(split, forecast_source, cfg, random_start=False)
    start_zone = cfg["sim"]["eval_start_zone"] if start_zone is None else start_zone
    init_fill = cfg["sim"]["init_fill_eval"] if init_fill is None else init_fill
    rows = []
    for d in dates or env.dates:
        opts = {"date": d, "init_fill": init_fill, "start_zone": start_zone}
        if n_trucks > 1:
            m = run_episode_multi(policy, env, n_trucks, opts)
        else:
            obs, _ = env.reset(seed=seed, options=opts)
            done = False
            while not done:
                obs, _, done, _, _ = env.step(policy.act(obs, env.action_masks()))
            m = env.episode_metrics()
        rows.append(flatten_metrics(m))
    return pd.DataFrame(rows)
