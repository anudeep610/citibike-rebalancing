"""Phase 5, task 8: NoOp, Random and Greedy on 5 rl_train days, sources none and perfect."""
import time

import pandas as pd

from cbr.config import load_config
from cbr.data.splits import dates_in_split
from cbr.rl.evaluate import evaluate_policy
from cbr.sim.env import RebalancingEnv
from cbr.sim.policies import GreedyPolicy, NoOpPolicy, RandomPolicy

cfg = load_config()
days = [str(d) for d in dates_in_split("rl_train", cfg)[::13][:5]]
rows = []
for src in ("none", "perfect"):
    env = RebalancingEnv("rl_train", src, cfg, random_start=False)
    zc = env.static["zone_cap"]
    for name, pol in (("noop", NoOpPolicy()), ("random", RandomPolicy(0)), ("greedy", GreedyPolicy(zc, cfg["greedy"]["target_fill"], cfg["greedy"]["min_imbalance_bikes"], cfg["sim"]["bikes_per_action"], cfg["sim"]["truck_capacity"]))):
        t = time.time()
        df = evaluate_policy(pol, "rl_train", src, dates=days, cfg=cfg, env=env)
        df["lost_rate_noop"] = df["noop_lost"] / df["pickup_attempts"]
        rows.append({"policy": name, "source": src, "days": len(df), "lost_rate_noop": df["lost_rate_noop"].mean(),
                     "lost": df["lost"].mean(), "trips_saved_vs_noop": df["trips_saved_vs_noop"].mean(),
                     "episode_return": df["episode_return"].mean(), "truck_km": df["truck_km"].mean(), "seconds": time.time() - t})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(cfg["paths"]["reports"] / "tables" / "sim_sanity.csv", index=False)
