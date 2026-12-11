"""Tabular Q-learning with a hand-made coarse state."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from cbr.rl.evaluate import evaluate_policy
from cbr.sim.env import RebalancingEnv

N_STATES = 6 * 20 * 3 * 20  # time bucket x truck zone x load bucket x hint zone = 7,200


def discretise(obs: np.ndarray, target_fill: float = 0.5, steps: int = 36) -> int:
    """Map the 125-dim observation to one of 7,200 states.

    time bucket: 6 blocks of 6 steps; truck zone; load bucket (empty / under half / over half);
    hint: the zone whose projected fill (fill + forecast next-hour net inflow) is farthest below target.
    """
    time_bucket = min(int(round(obs[124] * steps)) // 6, 5)
    truck_zone = int(np.argmax(obs[100:120]))
    load = obs[120]
    load_bucket = 0 if load == 0 else (1 if load < 0.5 else 2)
    hint = int(np.argmax(target_fill - (obs[0:20] + obs[60:80])))
    return ((time_bucket * 20 + truck_zone) * 3 + load_bucket) * 20 + hint


class TabularPolicy:
    """Greedy policy over a Q table (valid actions only)."""

    def __init__(self, Q: np.ndarray, target_fill: float = 0.5):
        self.Q, self.target = Q, target_fill

    def act(self, obs, mask) -> int:
        q = np.where(mask, self.Q[discretise(obs, self.target)], -np.inf)
        return int(np.argmax(q))


def train(cfg: dict, source: str, seed: int, out_dir: Path, quick: bool = False) -> pd.DataFrame:
    """Train for ``rl.tabular.episodes`` episodes; evaluate on rl_val every ``eval_every_episodes``; keep the best Q.

    Saves Q.npy (best by validation return), curve.csv and config_snapshot.yaml in ``out_dir``.
    """
    import yaml
    t = cfg["rl"]["tabular"]
    episodes = 60 if quick else t["episodes"]
    eval_every = 20 if quick else t["eval_every_episodes"]
    rng = np.random.default_rng(seed)
    env = RebalancingEnv("rl_train", source, cfg, random_start=True)
    val_env = RebalancingEnv("rl_val", source, cfg, random_start=False)
    tf = cfg["greedy"]["target_fill"]
    Q = np.zeros((N_STATES, env.action_space.n))
    best, best_Q, rows = -np.inf, Q.copy(), []
    gamma, alpha = cfg["rl"]["gamma"], t["alpha"]
    decay = 300 if quick else t["eps_decay_episodes"]
    t0 = time.time()
    for ep in range(1, episodes + 1):
        eps = max(t["eps_end"], t["eps_start"] - (t["eps_start"] - t["eps_end"]) * ep / decay)
        obs, _ = env.reset(seed=int(rng.integers(2 ** 31)))
        s, done = discretise(obs, tf), False
        while not done:
            mask = env.action_masks()
            if rng.random() < eps:
                a = int(rng.choice(np.flatnonzero(mask)))
            else:
                a = int(np.argmax(np.where(mask, Q[s], -np.inf)))
            obs, r, done, _, _ = env.step(a)
            s2 = discretise(obs, tf)
            nxt = 0.0 if done else np.max(np.where(env.action_masks(), Q[s2], -np.inf))
            Q[s, a] += alpha * (r + gamma * nxt - Q[s, a])
            s = s2
        if ep % eval_every == 0:
            df = evaluate_policy(TabularPolicy(Q, tf), "rl_val", source, cfg=cfg, env=val_env)
            ret, saved = df["episode_return"].mean(), df["trips_saved_vs_noop"].mean()
            rows.append({"episode": ep, "eps": eps, "val_return": ret, "val_trips_saved": saved, "seconds": time.time() - t0})
            print(rows[-1], flush=True)
            if ret > best:
                best, best_Q = ret, Q.copy()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "Q.npy", best_Q)
    curve = pd.DataFrame(rows)
    curve.to_csv(out_dir / "curve.csv", index=False)
    (out_dir / "config_snapshot.yaml").write_text(yaml.safe_dump({"rl": cfg["rl"], "sim": cfg["sim"], "reward": cfg["reward"], "source": source, "seed": seed}))
    return curve
