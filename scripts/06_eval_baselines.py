"""Phase 6: NoOp, Random(0), Greedy on rl_val for the available forecast sources -> reports/tables/rl_baselines_val.csv"""
import pandas as pd

from cbr.config import load_config
from cbr.rl.evaluate import evaluate_policy
from cbr.sim.env import RebalancingEnv
from cbr.sim.policies import GreedyPolicy, NoOpPolicy, RandomPolicy

cfg = load_config()
fc = cfg["paths"]["artifacts"] / "forecasts"
sources = [s for s in ("none", "perfect", "seasonal_naive", "best") if (fc / f"{s}.npz").exists()]
rows = []
for src in sources:
    env = RebalancingEnv("rl_val", src, cfg, random_start=False)
    g = cfg["greedy"]
    pols = {"noop": NoOpPolicy(), "random": RandomPolicy(0),
            "greedy": GreedyPolicy(env.static["zone_cap"], g["target_fill"], g["min_imbalance_bikes"], cfg["sim"]["bikes_per_action"], cfg["sim"]["truck_capacity"])}
    for name, pol in pols.items():
        df = evaluate_policy(pol, "rl_val", src, cfg=cfg, env=env)
        df.insert(0, "source", src); df.insert(0, "policy", name)
        rows.append(df)
        print(name, src, round(df["trips_saved_vs_noop"].mean(), 2), round(df["episode_return"].mean(), 2), flush=True)
allr = pd.concat(rows)
allr.to_csv(cfg["paths"]["reports"] / "tables" / "rl_baselines_val_days.csv", index=False)
summ = allr.groupby(["policy", "source"])[["trips_saved_vs_noop", "episode_return", "lost", "truck_km", "bikes_moved"]].agg(["mean", "std"])
summ.columns = ["_".join(c) for c in summ.columns]
summ.reset_index().to_csv(cfg["paths"]["reports"] / "tables" / "rl_baselines_val.csv", index=False)
