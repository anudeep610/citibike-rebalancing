"""Phase 4.5 (Module 2): KerasTuner Hyperband for a deep network + regularisation ablation."""
import argparse
import json

import keras
import keras_tuner as kt
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbr.config import load_config
from cbr.forecasting import models
from cbr.forecasting.datasets import ForecastSequence
from cbr.forecasting.train import LOSSES, compile_model, evaluate, fit, load_context, predict, save_model
from cbr.utils import seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
cfg = load_config()
seed = cfg["project"]["seed"]
seed_everything(seed)
f = cfg["forecast"]
ctx = load_context(cfg)
tab, figs = cfg["paths"]["reports"] / "tables", cfg["paths"]["reports"] / "figures"
loss = (tab / "best_loss.txt").read_text().strip() if (tab / "best_loss.txt").exists() else "mse"
L = f["lookback_dense"]
tr, va = ctx.issue_slots("forecast_train"), ctx.issue_slots("forecast_val")
if args.quick:
    tr, va = tr[:512], va[:256]
train_seq = ForecastSequence(ctx.windows, tr, "dense", L, f["batch_size"], shuffle=True, seed=seed)
val_seq = ForecastSequence(ctx.windows, va, "dense", L, f["batch_size"])


class DNNHyper(kt.HyperModel):
    """Hyperband search space."""

    def build(self, hp):
        cfg_hp = {"n_layers": hp.Int("n_layers", 2, 5), "units": hp.Choice("units", [64, 128, 256, 512]),
                  "dropout": hp.Float("dropout", 0.0, 0.5, step=0.1), "l2": hp.Choice("l2", [0.0, 1e-5, 1e-4, 1e-3]),
                  "batch_norm": hp.Boolean("batch_norm")}
        m = models.dnn(cfg_hp)
        compile_model(m, loss, hp.Float("lr", 1e-4, 1e-2, sampling="log"))
        return m


tuner = kt.Hyperband(DNNHyper(), objective="val_loss", max_epochs=3 if args.quick else f["tuner_max_epochs"],
                     factor=f["tuner_factor"], seed=seed, hyperband_iterations=1,
                     directory=str(cfg["paths"]["artifacts"] / ("tuner_quick" if args.quick else "tuner")), project_name="dnn")
tuner.search(train_seq, validation_data=val_seq, verbose=2)
best = tuner.get_best_hyperparameters(1)[0].values
print("best hp:", best)
(tab / ("m2_best_hp_quick.json" if args.quick else "m2_best_hp.json")).write_text(json.dumps(best))

# retrain the best configuration with the full callbacks
hp = {k: best[k] for k in ("n_layers", "units", "dropout", "l2", "batch_norm")}
seed_everything(seed)
m = models.dnn(hp)
h = fit(m, ctx, "dense", L, loss, best["lr"], quick=args.quick)
val_ops = ctx.issue_slots("forecast_val", ops=True)
print("dnn val:", evaluate(predict(m, ctx, val_ops, "dense", L), ctx, val_ops))
if not args.quick:
    save_model(m, cfg, "dnn", {"kind": "dense", "lookback": L, "config": best, "loss": loss})

# regularisation ablation (same architecture)
variants = {
    "a_none": (dict(hp, dropout=0.0, l2=0.0), 150, False),
    "b_dropout": (dict(hp, dropout=max(hp["dropout"], 0.3), l2=0.0), 150, False),
    "c_l2": (dict(hp, dropout=0.0, l2=max(hp["l2"], 1e-4)), 150, False),
    "d_dropout_l2_es": (dict(hp, dropout=max(hp["dropout"], 0.3), l2=max(hp["l2"], 1e-4)), None, True),
}
rows, curves = [], {}
for name, (vhp, epochs, es) in variants.items():
    seed_everything(seed)
    vm = models.dnn(vhp)
    vh = fit(vm, ctx, "dense", L, loss, best["lr"], quick=args.quick, max_epochs=epochs, use_callbacks=es)
    met = evaluate(predict(vm, ctx, val_ops, "dense", L), ctx, val_ops)
    rows.append({"variant": name, **vhp, "epochs": len(vh), "final_train_loss": vh["loss"].iloc[-1],
                 "best_val_loss": vh["val_loss"].min(), **{f"val_{k}": v for k, v in met.items()}})
    curves[name] = vh
    print(rows[-1], flush=True)
suffix = "_quick" if args.quick else ""
pd.DataFrame(rows).to_csv(tab / f"m2_regularisation{suffix}.csv", index=False)
fig, axs = plt.subplots(1, len(curves), figsize=(4 * len(curves), 3.5), sharey=True)
for ax, (name, vh) in zip(axs, curves.items()):
    ax.plot(vh["loss"], label="train"); ax.plot(vh["val_loss"], label="val"); ax.set_title(name); ax.set_xlabel("epoch"); ax.set_yscale("log")
axs[0].legend(); fig.savefig(figs / f"m2_regularisation_curves{suffix}.png", dpi=130, bbox_inches="tight")
