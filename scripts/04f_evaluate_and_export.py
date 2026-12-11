"""Phase 4.8: evaluate all forecasters, pick the best, export forecasts for the RL period and stress test."""
import argparse
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from cbr.config import load_config
from cbr.data.splits import dates_in_split
from cbr.forecasting import baselines, metrics
from cbr.forecasting.datasets import Windows
from cbr.forecasting.train import Context, evaluate, load_context, load_model, model_dir, predict, truth

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
cfg = load_config()
tab, figs, art = cfg["paths"]["reports"] / "tables", cfg["paths"]["reports"] / "figures", cfg["paths"]["artifacts"] / "forecasts"
(art / "shift").mkdir(parents=True, exist_ok=True)
NEURAL = [n for n in ("mlp", "dnn", "rnn_best", "cnn_lstm") if (model_dir(cfg) / f"{n}.keras").exists()]
zones = pd.read_parquet(cfg["paths"]["processed"] / "zones.parquet")
region = zones.set_index("zone")["region"]
ctx = load_context(cfg, with_grid="cnn_lstm" in NEURAL)
ctx_s = load_context(cfg, shift=True, with_grid="cnn_lstm" in NEURAL)
lag = cfg["forecast"]["seasonal_lag"]
train_mask = ctx.slots["date"].isin({pd.Timestamp(d) for d in dates_in_split("forecast_train", cfg)}).to_numpy()
wk_main = (ctx.slots["is_weekend"] | ctx.slots["is_holiday"]).to_numpy()
table = baselines.fit_hist_avg(ctx.counts, ctx.slots["slot_of_day"].to_numpy(), wk_main, train_mask)
loaded = {n: load_model(cfg, n) for n in NEURAL}


def predictor(name):
    """Return f(ctx, ts) -> unscaled predictions (n, 4, Z, 2)."""
    if name == "seasonal_naive":
        return lambda c, ts: baselines.seasonal_naive(c.counts, ts, lag)
    if name == "hist_avg":
        return lambda c, ts: baselines.hist_avg(table, c.slots["slot_of_day"].to_numpy(),
                                                (c.slots["is_weekend"] | c.slots["is_holiday"]).to_numpy(), ts)
    m, meta = loaded[name]
    return lambda c, ts: predict(m, c, ts, meta["kind"], meta["lookback"])


MODELS = ["seasonal_naive", "hist_avg"] + NEURAL
rows, bd = [], []
for split in ("forecast_val", "forecast_test"):
    for subset in ("all", "ops"):
        ts = ctx.issue_slots(split, ops=(subset == "ops"))
        if args.quick:
            ts = ts[:300]
        y = truth(ctx, ts)
        sod = ctx.slots["slot_of_day"].to_numpy()
        for name in MODELS:
            p = predictor(name)(ctx, ts)
            rows.append({"split": split, "subset": subset, "model": name, **evaluate(p, ctx, ts)})
            if split == "forecast_test" and subset == "ops":
                tgt = ts[:, None] + np.arange(4)[None, :]
                d = metrics.breakdown(y, p, {
                    "horizon": np.tile(np.arange(4), (len(ts), 1)),
                    "slot_of_day": sod[ts],
                    "weekend_holiday": wk_main[ts],
                    "rainy": (ctx.slots["precip_mm"].to_numpy()[tgt] >= cfg["forecast"]["rain_threshold_mm"]),
                    "zone": np.arange(20),
                    "region": np.array([region[z] for z in range(20)]),
                })
                bd.append(d.assign(model=name))
res = pd.DataFrame(rows)
suffix = "_quick" if args.quick else ""
for split in ("val", "test"):
    res[res["split"] == f"forecast_{split}"].drop(columns="split").to_csv(tab / f"forecast_results_{split}{suffix}.csv", index=False)
bd = pd.concat(bd)
bd.to_csv(tab / f"forecast_breakdown_test{suffix}.csv", index=False)
print(res[(res["split"] == "forecast_val") & (res["subset"] == "ops")].round(3).to_string())

# ---- selection: the neural model with the lowest validation MAE on ops slots
val = res[(res["split"] == "forecast_val") & (res["subset"] == "ops")].set_index("model")
best = val.loc[NEURAL, "MAE"].idxmin()
assert val.loc[best, "MAE"] < val.loc["seasonal_naive", "MAE"], "best neural model does not beat seasonal_naive: hard stop"
if args.quick:
    raise SystemExit(0)
(model_dir(cfg) / "best.json").write_text(json.dumps({"best_overall": best, "val_MAE_ops": float(val.loc[best, "MAE"])}))
print("best overall:", best)

# ---- figures
m = bd[(bd["group"] == "horizon")].pivot(index="value", columns="model", values="MAE")
ax = m.plot(marker="o", figsize=(7, 4)); ax.set_xlabel("horizon step (30 min)"); ax.set_ylabel("test MAE (trips)")
ax.figure.savefig(figs / "forecast_mae_by_horizon.png", dpi=130, bbox_inches="tight"); plt.close(ax.figure)
m = bd[(bd["group"] == "slot_of_day")].assign(value=lambda d: d["value"].astype(int)).pivot(index="value", columns="model", values="MAE")
ax = m.plot(figsize=(9, 4)); ax.set_xlabel("slot of day"); ax.set_ylabel("test MAE (trips)")
ax.figure.savefig(figs / "forecast_mae_by_hour.png", dpi=130, bbox_inches="tight"); plt.close(ax.figure)

ts_test = ctx.issue_slots("forecast_test", ops=True)
y_t = truth(ctx, ts_test)
p_best = predictor(best)(ctx, ts_test)
p_nv = predictor("seasonal_naive")(ctx, ts_test)
zs = 1 - np.abs(p_best - y_t).mean(axis=(0, 1, 3)) / np.abs(p_nv - y_t).mean(axis=(0, 1, 3))
fig, ax = plt.subplots(figsize=(5, 8))
sc = ax.scatter(zones["centroid_lon"], zones["centroid_lat"], c=zs, s=300, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
for _, r in zones.iterrows():
    ax.annotate(int(r["zone"]), (r["centroid_lon"], r["centroid_lat"]), ha="center", va="center", fontsize=8)
plt.colorbar(sc, label=f"skill of {best} vs seasonal naive"); ax.set_title("Per-zone skill (test, ops)")
fig.savefig(figs / "forecast_zone_skill_map.png", dpi=130, bbox_inches="tight"); plt.close(fig)

busy = int(np.argmax(ctx.counts[:, 0::2].mean(axis=0)))  # zone with most pickups
week = ts_test[(ctx.slots["date"].to_numpy()[ts_test] >= np.datetime64("2024-10-14")) & (ctx.slots["date"].to_numpy()[ts_test] < np.datetime64("2024-10-21"))]
h0 = lambda t: truth(ctx, t)[:, 0, busy, 0]
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(h0(week), label="actual"); ax.plot(predictor(best)(ctx, week)[:, 0, busy, 0], label=f"{best} (h=0)")
ax.set_title(f"Zone {busy} pickups, week of 2024-10-14 (issue slots 06:00-24:00)"); ax.legend()
fig.savefig(figs / "forecast_actual_vs_pred.png", dpi=130, bbox_inches="tight"); plt.close(fig)

pngs = [figs / n for n in ("m1_training_curves.png", "m2_regularisation_curves.png", "m3_rnn_curves.png") if (figs / n).exists()]
fig, axs = plt.subplots(len(pngs), 1, figsize=(10, 4 * len(pngs)))
for a, p in zip(np.atleast_1d(axs), pngs):
    a.imshow(mpimg.imread(p)); a.axis("off"); a.set_title(p.stem)
fig.savefig(figs / "forecast_training_curves_combined.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# ---- export forecasts (n_days, 36, 4, 20, 2) for the RL period and the post-period days
def padded(c: Context) -> Context:
    """Append 4 dummy slots so issue slots near the timeline end can be built (covariates repeat the last row)."""
    w = c.windows
    cov = np.concatenate([w.cov, np.repeat(w.cov[-1:], 4, axis=0)])
    cs = np.concatenate([w.counts_s, np.zeros((4, w.counts_s.shape[1]), np.float32)])
    grid = w.grid
    if grid is not None:
        grid = np.concatenate([np.asarray(grid), np.zeros((4,) + grid.shape[1:], grid.dtype)])
    return Context(c.slots, c.counts, Windows(cs, cov, grid, w.g), c.scale, c.stats, c.cfg, c.day0)


def export(c: Context, dates, name, folder):
    cp = padded(c)
    day_idx = np.array([(pd.Timestamp(d) - c.day0).days for d in dates])
    ts = (day_idx[:, None] * 48 + cfg["time"]["episode_start_slot"] + np.arange(cfg["time"]["episode_steps"])[None, :]).ravel()
    pred = predictor(name)(cp, ts) if name in ("seasonal_naive", "hist_avg") else None
    if pred is None:
        m, meta = loaded[name]
        pred = predict(m, cp, ts, meta["kind"], meta["lookback"])
    pred = pred.reshape(len(dates), cfg["time"]["episode_steps"], 4, 20, 2).astype(np.float32)
    np.savez(folder / f"{name}.npz", dates=np.array([str(d) for d in dates]), pred=pred)


rl_dates = sorted(d for s in ("rl_train", "rl_val", "rl_test") for d in dates_in_split(s, cfg))
post = dates_in_split("shift_post", cfg)
for name in NEURAL:
    export(ctx, rl_dates, name, art)
    export(ctx_s, post, name, art / "shift")
for ext in (art, art / "shift"):
    (ext / "best.npz").write_bytes((ext / f"{best}.npz").read_bytes())  # best = a copy of the best model's file
print("exported", NEURAL, "+ best")

# ---- raw absolute errors for E5 (stress windows, ops issue slots)
raw = []
for period, dates in (("pre", dates_in_split("shift_forecast_pre", cfg)), ("post", dates_in_split("shift_forecast_post", cfg))):
    ts = ctx_s.issue_slots(dates=dates, ops=True)
    y = truth(ctx_s, ts)
    nv = predictor("seasonal_naive")(ctx_s, ts)
    for name in MODELS:
        p = predictor(name)(ctx_s, ts)
        ae = np.abs(p - y).sum(axis=(1, 3))      # (n, Z): summed over horizon and direction
        ys = y.sum(axis=(1, 3))
        aen = np.abs(nv - y).sum(axis=(1, 3))
        df = pd.DataFrame({"model": name, "period": period, "t": np.repeat(ts, 20), "zone": np.tile(np.arange(20), len(ts)),
                           "abs_err": ae.ravel(), "y_sum": ys.ravel(), "abs_err_naive": aen.ravel()})
        raw.append(df)
pd.concat(raw).to_csv(tab / "forecast_shift_raw.csv", index=False)
print("done")
