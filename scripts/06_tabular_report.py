"""Phase 6: tabular Q learning-curve figure, policy heatmap and the check table (reads saved Q tables)."""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbr.config import load_config
from cbr.rl.evaluate import evaluate_policy
from cbr.rl.tabular_q import TabularPolicy
from cbr.sim.env import RebalancingEnv

source = sys.argv[1] if len(sys.argv) > 1 else "perfect"
cfg = load_config()
base = cfg["paths"]["artifacts"] / "models" / "tabular"
figs, tabs = cfg["paths"]["reports"] / "figures", cfg["paths"]["reports"] / "tables"
seeds = cfg["rl"]["seeds"]
curves = [pd.read_csv(base / f"{source}_seed{s}" / "curve.csv") for s in seeds]
fig, ax = plt.subplots(figsize=(8, 4))
for s, c in zip(seeds, curves):
    ax.plot(c["episode"], c["val_return"], label=f"seed {s}", alpha=0.8)
rb = pd.read_csv(tabs / "rl_baselines_val.csv").set_index(["policy", "source"])
for pol, ls in (("random", ":"), ("greedy", "--")):
    ax.axhline(rb.loc[(pol, source), "episode_return_mean"], color="k", linestyle=ls, label=f"{pol} ({source})")
ax.set_xlabel("training episode"); ax.set_ylabel("rl_val mean episode return"); ax.legend(fontsize=7)
fig.savefig(figs / f"tabular_learning_curve_{source}.png", dpi=130, bbox_inches="tight"); plt.close(fig)

env = RebalancingEnv("rl_val", source, cfg, random_start=False)
rows = []
for s in seeds:
    Q = np.load(base / f"{source}_seed{s}" / "Q.npy")
    df = evaluate_policy(TabularPolicy(Q, cfg["greedy"]["target_fill"]), "rl_val", source, cfg=cfg, env=env)
    rows.append({"seed": s, "val_trips_saved": df["trips_saved_vs_noop"].mean(), "val_return": df["episode_return"].mean(),
                 "visited_states": int((np.abs(Q).sum(axis=1) > 0).sum()), "first_eval_return": curves[s]["val_return"].iloc[0],
                 "best_eval_return": curves[s]["val_return"].max(), "final_eval_return": curves[s]["val_return"].iloc[-1]})
res = pd.DataFrame(rows)
res["random_trips_saved"] = rb.loc[("random", source), "trips_saved_vs_noop_mean"]
res["greedy_trips_saved"] = rb.loc[("greedy", source), "trips_saved_vs_noop_mean"]
res.to_csv(tabs / f"tabular_q_val_{source}.csv", index=False)
print(res.round(2).to_string())

# policy heatmap: preferred action of the best seed in mid-day states (time bucket 2) with the truck at zone 10 and load bucket 0/2, by hint zone
Q = np.load(base / f"{source}_seed{seeds[0]}" / "Q.npy")
from cbr.rl.tabular_q import N_STATES
acts = np.full((6, 20), -1)
for tb in range(6):
    for h in range(20):
        sid = ((tb * 20 + 10) * 3 + 0) * 20 + h  # truck in zone 10, empty
        acts[tb, h] = int(np.argmax(Q[sid])) if np.abs(Q[sid]).sum() > 0 else -1
fig, ax = plt.subplots(figsize=(9, 3.5))
im = ax.imshow(np.where(acts < 0, np.nan, acts), aspect="auto", cmap="tab20", vmin=0, vmax=40)
ax.set_xlabel("hint zone (most under target)"); ax.set_ylabel("time bucket (3 h blocks from 06:00)")
ax.set_title("Greedy action (0 noop, 1-20 pickup zone, 21-40 dropoff zone); truck in zone 10, empty"); plt.colorbar(im)
fig.savefig(figs / "tabular_policy.png", dpi=130, bbox_inches="tight")
