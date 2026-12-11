"""Phase 4.7: CNN-LSTM on city grid images."""
import argparse
import time

import pandas as pd

from cbr.config import load_config
from cbr.forecasting import models
from cbr.forecasting.train import evaluate, fit, load_context, predict, save_model
from cbr.utils import seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--lookback", type=int, default=None, help="override (plan: reduce to 12 if an epoch takes > 10 min)")
args = ap.parse_args()
cfg = load_config()
f = cfg["forecast"]
L = args.lookback or f["lookback_cnn"]
ctx = load_context(cfg, with_grid=True)
tab = cfg["paths"]["reports"] / "tables"
loss = (tab / "best_loss.txt").read_text().strip() if (tab / "best_loss.txt").exists() else "mse"
seed_everything(cfg["project"]["seed"])
m = models.cnn_lstm(L, cfg["grid"]["rows"], cfg["grid"]["cols"])
t0 = time.time()
h = fit(m, ctx, "cnn", L, loss, f["learning_rate"], quick=args.quick)
print(f"{len(h)} epochs in {time.time() - t0:.0f}s ({(time.time() - t0) / len(h):.0f}s/epoch)")
val_ops = ctx.issue_slots("forecast_val", ops=True)
met = evaluate(predict(m, ctx, val_ops, "cnn", L), ctx, val_ops)
print(met)
suffix = "_quick" if args.quick else ""
pd.DataFrame([{"lookback": L, "epochs": len(h), **{f"val_{k}": v for k, v in met.items()}}]).to_csv(tab / f"m4_cnn_lstm{suffix}.csv", index=False)
h.to_csv(tab / f"m4_cnn_lstm_curve{suffix}.csv", index=False)
if not args.quick:
    save_model(m, cfg, "cnn_lstm", {"kind": "cnn", "lookback": L, "loss": loss})
