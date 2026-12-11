"""Phase 9: all Section 10.8 figures, drawn from the saved tables and curves (skips figures whose inputs are missing)."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbr.config import load_config

cfg = load_config()
tab, figs = cfg["paths"]["reports"] / "tables", cfg["paths"]["reports"] / "figures"
models = cfg["paths"]["artifacts"] / "models"
seeds = cfg["rl"]["seeds"]


def read(name):
    p = tab / name
    return pd.read_csv(p) if p.exists() else None


def save(fig, name):
    fig.savefig(figs / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---- learning curves (x = environment steps; one episode = 36 steps)
fig, ax = plt.subplots(figsize=(9, 5))
for src in ("none", "best", "perfect"):
    cs = [pd.read_csv(models / "dqn" / f"{src}_seed{s}" / "curve.csv") for s in seeds if (models / "dqn" / f"{src}_seed{s}" / "curve.csv").exists()]
    if cs:
        n = min(len(c) for c in cs)
        m = np.mean([c["val_trips_saved"].to_numpy()[:n] for c in cs], axis=0)
        sd = np.std([c["val_trips_saved"].to_numpy()[:n] for c in cs], axis=0)
        x = cs[0]["step"].to_numpy()[:n]
        ax.plot(x, m, label=f"DQN {src}"); ax.fill_between(x, m - sd, m + sd, alpha=0.2)
for kind, col in (("reinforce", "episode"), ("tabular", "episode")):
    cs = [pd.read_csv(models / kind / f"best_seed{s}" / "curve.csv") for s in seeds if (models / kind / f"best_seed{s}" / "curve.csv").exists()]
    if cs:
        n = min(len(c) for c in cs)
        m = np.mean([c["val_trips_saved"].to_numpy()[:n] for c in cs], axis=0)
        ax.plot(cs[0][col].to_numpy()[:n] * 36, m, "--", label=f"{kind} best")
rb = read("rl_baselines_val.csv")
if rb is not None:
    for pol, ls in (("random", ":"), ("greedy", "-.")):
        v = rb[(rb["policy"] == pol) & (rb["source"] == "perfect")]["trips_saved_vs_noop_mean"]
        if len(v):
            ax.axhline(v.iloc[0], color="k", linestyle=ls, linewidth=0.8, label=f"{pol} (perfect)")
ax.set_xlabel("environment steps"); ax.set_ylabel("rl_val trips saved per day"); ax.legend(fontsize=7)
save(fig, "rl_learning_curves.png")

days = read("rl_e1_days.csv")
if days is not None:
    pday = days.groupby(["policy", "source", "date"])["trips_saved_vs_noop"].mean().reset_index()
    pday["label"] = pday["policy"] + "\n" + pday["source"]
    order = [l for l in pday["label"].unique()]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.boxplot([pday[pday["label"] == l]["trips_saved_vs_noop"] for l in order])
    ax.set_xticklabels(order)
    ax.tick_params(axis="x", labelsize=6); ax.set_ylabel("trips saved per day (rl_test, mean over seeds)")
    save(fig, "rl_trips_saved_box.png")

fvt = read("rl_forecast_value.csv")
if fvt is not None:
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(fvt))
    ax.bar(x - 0.2, fvt["greedy_trips_saved"], 0.4, label="Greedy")
    ax.bar(x + 0.2, fvt["dqn_trips_saved"].fillna(0), 0.4, label="DQN (where trained)")
    ax.set_xticks(x); ax.set_xticklabels(fvt["source"], rotation=30); ax.set_ylabel("trips saved per day (rl_test)"); ax.legend()
    save(fig, "rl_forecast_value.png")
    e1 = read("rl_e1_summary.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, lab in zip(axs, ("MAE", "decision_MAE"), ("standard MAE (trips per zone-direction-slot)", "decision error (MAE of next-hour net inflow per zone)")):
        ax.scatter(fvt[col], fvt["greedy_trips_saved"], label="Greedy", s=40)
        for _, r in fvt.iterrows():
            ax.annotate(r["source"], (r[col], r["greedy_trips_saved"]), fontsize=7)
        d = fvt.dropna(subset=["dqn_trips_saved"])
        ax.scatter(d[col], d["dqn_trips_saved"], marker="x", color="C3", label="DQN", s=50)
        ax.set_xlabel(lab); ax.set_ylabel("trips saved per day")
    axs[0].legend(); save(fig, "rl_mae_vs_trips_saved.png")

for name, key, fig_name, xlab in (("rl_e2_fleet.csv", "n_trucks", "rl_fleet.png", "number of trucks"), ("rl_e3_initfill.csv", "init_fill", "rl_initfill.png", "initial fill")):
    d = read(name)
    if d is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        for (p, s), g in d.groupby(["policy", "source"]):
            ax.errorbar(g[key], g["trips_saved_vs_noop_mean"], yerr=g["trips_saved_vs_noop_seed_sd"].fillna(0), marker="o", label=f"{p} {s}")
        ax.set_xlabel(xlab); ax.set_ylabel("trips saved per day (rl_test)"); ax.legend(fontsize=7)
        save(fig, fig_name)

# ---- one-day timeline and where the truck goes (DQN best, seed 0)
if (models / "dqn" / "best_seed0" / "best.keras").exists():
    from cbr.rl.agents import load_policy
    from cbr.sim.env import RebalancingEnv
    env = RebalancingEnv("rl_test", "best", cfg, random_start=False)
    pol = load_policy("dqn", "best", 0, cfg, env.static["zone_cap"])
    dates = sorted(env.dates)
    dests = np.zeros((2, 20))
    for i, d in enumerate(dates):
        obs, _ = env.reset(seed=0, options={"date": d, "init_fill": cfg["sim"]["init_fill_eval"], "start_zone": cfg["sim"]["eval_start_zone"]})
        done = False
        while not done:
            a = pol.act(obs, env.action_masks())
            if a:
                dests[0 if a <= 20 else 1, (a - 1) % 20] += 1
            obs, _, done, _, _ = env.step(a)
            if i == 0:
                pass
        if i == 0:
            empty_dqn = [(b == 0).sum() for b in env.history["bikes"]]
            empty_noop = [(b == 0).sum() for b in env.noop["bikes"]]
            lost_dqn, lost_noop = env.history["lost_cum"], env.noop["counters"][:, 1].cumsum()
            acts, zones_t = env.history["action"], env.history["truck_zone"]
    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    x = np.arange(36) / 2 + 6
    axs[0].plot(x, empty_noop, label="no-op"); axs[0].plot(x, empty_dqn, label="DQN"); axs[0].set_ylabel("empty stations"); axs[0].legend()
    axs[1].plot(x, lost_noop, label="no-op"); axs[1].plot(x, lost_dqn, label="DQN"); axs[1].set_ylabel("cumulative lost pickups")
    axs[2].step(x, zones_t, where="post"); axs[2].set_ylabel("truck zone"); axs[2].set_xlabel("hour of day")
    axs[0].set_title(f"{dates[0]}: DQN (best forecasts, seed 0)")
    save(fig, "rl_day_timeline.png")
    fig, ax = plt.subplots(figsize=(10, 3))
    im = ax.imshow(dests, aspect="auto", cmap="viridis"); ax.set_yticks([0, 1]); ax.set_yticklabels(["pickup", "dropoff"])
    ax.set_xlabel("zone (0 = south)"); plt.colorbar(im, label="actions over rl_test days"); ax.set_title("Where the DQN truck goes")
    save(fig, "rl_where_truck_goes.png")

# ---- stress test
dp = read("shift_daily_pickups.csv")
if dp is not None:
    dp["date"] = pd.to_datetime(dp["date"])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dp["date"], dp["crz"], label="inside congestion zone"); ax.plot(dp["date"], dp["outside"], label="outside")
    ax.axvline(pd.Timestamp("2025-01-05"), color="k", linestyle="--"); ax.set_ylabel("daily Manhattan pickups"); ax.legend()
    save(fig, "shift_daily_pickups.png")
w = read("shift_forecast_wape.csv")
if w is not None:
    w = w[w["model"].isin(["seasonal_naive", "hist_avg", "mlp", "dnn", "rnn_best", "cnn_lstm"])]
    fig, ax = plt.subplots(figsize=(10, 4))
    w["grp"] = w["region"] + "/" + w["period"]
    p = w.pivot(index="model", columns="grp", values="WAPE")[["crz/pre", "crz/post", "outside/pre", "outside/post"]]
    p.plot.bar(ax=ax); ax.set_ylabel("WAPE (ops issue slots)")
    save(fig, "shift_forecast_wape.png")
r = read("shift_rl_region.csv")
if r is not None:
    r["lab"] = r["policy"] + " " + r["source"]
    fig, ax = plt.subplots(figsize=(8, 4))
    r["grp"] = r["region"] + "/" + r["period"]
    p = r.pivot(index="lab", columns="grp", values="served_rate")[["crz/pre", "crz/post", "outside/pre", "outside/post"]]
    p.plot.bar(ax=ax); ax.set_ylim(p.min().min() - 0.01, 1.0); ax.set_ylabel("served rate")
    save(fig, "shift_rl_served.png")
