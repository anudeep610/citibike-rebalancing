"""Phase 4.4 (Module 1): single-layer network and MLP experiments on activation, loss and learning rate."""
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
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
cfg = load_config()
seed_everything(cfg["project"]["seed"])
ctx = load_context(cfg)
tab = cfg["paths"]["reports"] / "tables"
out_csv = tab / ("m1_mlp_grid_quick.csv" if args.quick else "m1_mlp_grid.csv")
val_ops = ctx.issue_slots("forecast_val", ops=True)
L = cfg["forecast"]["lookback_dense"]
rows, curves = [], {}


def run(kind_name: str, act: str, loss: str, lr: float):
    """Train one configuration and record validation metrics (ops issue slots only)."""
    seed_everything(cfg["project"]["seed"])
    m = models.single_layer() if kind_name == "single_layer" else models.mlp(act=act)
    h = fit(m, ctx, "dense", L, loss, lr, quick=args.quick)
    met = evaluate(predict(m, ctx, val_ops, "dense", L), ctx, val_ops)
    rows.append({"model": kind_name, "activation": act, "loss": loss, "lr": lr, "epochs": len(h),
                 "best_val_loss": h["val_loss"].min(), **{f"val_{k}": v for k, v in met.items()}})
    curves[f"{kind_name}-{act}-{loss}-{lr}"] = h
    print(rows[-1], flush=True)
    return m, rows[-1]


# stage 1: activation x loss at lr 1e-3 (selection by validation decision-agnostic MAE on ops slots)
stage1 = [run("mlp", a, l, 1e-3) for a in ("relu", "tanh", "sigmoid") for l in ("mse", "mae", "huber")]
best1 = min((r for _, r in stage1), key=lambda r: r["val_MAE"])
# stage 2: learning rate for the best activation/loss
stage2 = [run("mlp", best1["activation"], best1["loss"], lr) for lr in (1e-2, 1e-4)]
cands = [(m, r) for m, r in stage1 + stage2 if r["model"] == "mlp"]
cands = [c for c in cands]  # the lr=1e-3 run of the best config is already in stage1
best_m, best_r = min(cands, key=lambda c: c[1]["val_MAE"])
# stage 3: single-layer network with the best loss
run("single_layer", "softplus", best1["loss"], 1e-3)
pd.DataFrame(rows).to_csv(out_csv, index=False)
print("best mlp:", best_r)
if not args.quick:
    save_model(best_m, cfg, "mlp", {"kind": "dense", "lookback": L, "config": {k: best_r[k] for k in ("activation", "loss", "lr")}})
    (tab / "best_loss.txt").write_text(best_r["loss"])
fig, ax = plt.subplots(figsize=(9, 5))
for k, h in curves.items():
    ax.plot(h["val_loss"], label=k, linewidth=1)
ax.set_xlabel("epoch"); ax.set_ylabel("validation loss (scaled)"); ax.set_yscale("log"); ax.legend(fontsize=6)
fig.savefig(cfg["paths"]["reports"] / "figures" / ("m1_training_curves_quick.png" if args.quick else "m1_training_curves.png"), dpi=130, bbox_inches="tight")
