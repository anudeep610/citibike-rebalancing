"""Phase 4.6 (Module 3): SimpleRNN vs LSTM vs GRU, lookback 24 vs 96."""
import argparse

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbr.config import load_config
from cbr.forecasting import models
from cbr.forecasting.train import evaluate, fit, load_context, predict, save_model
from cbr.utils import seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
cfg = load_config()
f = cfg["forecast"]
ctx = load_context(cfg)
tab = cfg["paths"]["reports"] / "tables"
loss = (tab / "best_loss.txt").read_text().strip() if (tab / "best_loss.txt").exists() else "mse"
val_ops = ctx.issue_slots("forecast_val", ops=True)
rows, curves, best = [], {}, None
for cell in ("SimpleRNN", "LSTM", "GRU"):
    for L in (f["lookback_rnn"], f["lookback_rnn_long"]):
        seed_everything(cfg["project"]["seed"])
        m = models.rnn(cell, L)
        h = fit(m, ctx, "rnn", L, loss, f["learning_rate"], quick=args.quick)
        met = evaluate(predict(m, ctx, val_ops, "rnn", L), ctx, val_ops)
        rows.append({"cell": cell, "lookback": L, "epochs": len(h), "best_val_loss": h["val_loss"].min(),
                     **{f"val_{k}": v for k, v in met.items()}})
        curves[f"{cell}-L{L}"] = h
        print(rows[-1], flush=True)
        if best is None or met["MAE"] < best[0]:
            best = (met["MAE"], m, cell, L)
suffix = "_quick" if args.quick else ""
pd.DataFrame(rows).to_csv(tab / f"m3_rnn_grid{suffix}.csv", index=False)
if not args.quick:
    save_model(best[1], cfg, "rnn_best", {"kind": "rnn", "lookback": best[3], "cell": best[2], "loss": loss})
fig, ax = plt.subplots(figsize=(9, 5))
for k, h in curves.items():
    ax.plot(h["val_loss"], label=k)
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("validation loss"); ax.legend()
fig.savefig(cfg["paths"]["reports"] / "figures" / f"m3_rnn_curves{suffix}.png", dpi=130, bbox_inches="tight")
