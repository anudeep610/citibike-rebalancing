"""Shared training/evaluation helpers for all forecasting models."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from cbr.data.splits import dates_in_split
from cbr.forecasting import baselines, metrics
from cbr.forecasting.datasets import (ForecastSequence, Windows, build_cov, fit_stats, flatten_counts,
                                      load_stats, save_stats)

LOSSES = {"mse": "mse", "mae": "mae", "huber": keras.losses.Huber(delta=1.0)}


@dataclass
class Context:
    """Everything needed to build inputs and evaluate on one timeline (main or stress test)."""
    slots: pd.DataFrame
    counts: np.ndarray        # (T, 40) unscaled
    windows: Windows
    scale: np.ndarray         # (40,)
    stats: dict
    cfg: dict
    day0: pd.Timestamp        # date of slot 0

    def issue_slots(self, split: str | None = None, dates: list | None = None, ops: bool = False) -> np.ndarray:
        """Valid issue slots whose own date lies in the split (or ``dates``); ``ops`` = slot_of_day 12..47."""
        dset = {pd.Timestamp(d) for d in (dates if dates is not None else dates_in_split(split, self.cfg))}
        ts = self.windows.valid_slots()
        sel = self.slots["date"].isin(dset).to_numpy()[ts]
        if ops:
            sel &= self.slots["slot_of_day"].to_numpy()[ts] >= self.cfg["time"]["episode_start_slot"]
        return ts[sel]


def load_context(cfg: dict, shift: bool = False, with_grid: bool = False) -> Context:
    """Load slots/flows (and grid frames) for the main or the stress-test timeline.

    Scalers are fitted on forecast_train slots of the MAIN timeline only, saved to
    ``artifacts/models/forecast/stats.json`` and then reused unchanged for the stress test.
    """
    proc = cfg["paths"]["processed"] / ("shift" if shift else "")
    slots = pd.read_parquet(proc / "slots.parquet")
    flows = np.load(proc / "zone_flows.npy")
    grid = np.load(proc / "grid_frames.npy", mmap_mode="r") if with_grid else None
    stats_path = cfg["paths"]["artifacts"] / "models" / "forecast" / "stats.json"
    if not stats_path.exists():
        assert not shift, "fit the scalers on the main timeline first"
        main_g = np.load(cfg["paths"]["processed"] / "grid_frames.npy", mmap_mode="r")
        train_dates = {pd.Timestamp(d) for d in dates_in_split("forecast_train", cfg)}
        mask = slots["date"].isin(train_dates).to_numpy()
        save_stats(fit_stats(slots, flows, main_g, mask), stats_path)
    stats = load_stats(stats_path)
    scale = np.asarray(stats["scale"], dtype=np.float32)
    counts = flatten_counts(flows)
    windows = Windows(counts / scale, build_cov(slots, stats), grid, stats.get("g", 1.0))
    return Context(slots, counts, windows, scale, stats, cfg, pd.Timestamp(slots["date"].iloc[0]))


def compile_model(model: keras.Model, loss: str, lr: float) -> None:
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=LOSSES[loss])


def callbacks(cfg: dict) -> list:
    f = cfg["forecast"]
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=f["early_stopping_patience"], restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=f["reduce_lr_factor"], patience=f["reduce_lr_patience"])]


def fit(model: keras.Model, ctx: Context, kind: str, lookback: int, loss: str, lr: float, quick: bool = False,
        max_epochs: int | None = None, use_callbacks: bool = True, seed: int = 0) -> pd.DataFrame:
    """Train on forecast_train, validate on forecast_val. Returns the history as a DataFrame."""
    f = ctx.cfg["forecast"]
    tr, va = ctx.issue_slots("forecast_train"), ctx.issue_slots("forecast_val")
    if quick:
        tr, va = tr[:512], va[:256]
    compile_model(model, loss, lr)
    epochs = 2 if quick else (max_epochs or f["max_epochs"])
    hist = model.fit(ForecastSequence(ctx.windows, tr, kind, lookback, f["batch_size"], shuffle=True, seed=seed),
                     validation_data=ForecastSequence(ctx.windows, va, kind, lookback, f["batch_size"]),
                     epochs=epochs, callbacks=callbacks(ctx.cfg) if use_callbacks else [], verbose=2)
    return pd.DataFrame(hist.history)


def predict(model: keras.Model, ctx: Context, ts: np.ndarray, kind: str, lookback: int) -> np.ndarray:
    """Unscaled predictions (n, 4, Z, 2) for issue slots ``ts``."""
    seq = ForecastSequence(ctx.windows, ts, kind, lookback, 256)
    out = model.predict(seq, verbose=0)  # (n, 160) scaled
    return (out.reshape(len(ts), 4, -1) * ctx.scale[None, None, :]).reshape(len(ts), 4, -1, 2)


def truth(ctx: Context, ts: np.ndarray) -> np.ndarray:
    """Unscaled true counts (n, 4, Z, 2) of slots t..t+3."""
    idx = ts[:, None] + np.arange(4)[None, :]
    return ctx.counts[idx].reshape(len(ts), 4, -1, 2)


def evaluate(pred: np.ndarray, ctx: Context, ts: np.ndarray) -> dict:
    """Headline metrics for predictions on issue slots ``ts`` (vs seasonal naive for the skill)."""
    return metrics.summarize(truth(ctx, ts), pred, baselines.seasonal_naive(ctx.counts, ts, ctx.cfg["forecast"]["seasonal_lag"]))


def model_dir(cfg: dict) -> Path:
    d = cfg["paths"]["artifacts"] / "models" / "forecast"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_model(model: keras.Model, cfg: dict, name: str, meta: dict) -> None:
    """Save ``<name>.keras`` plus a JSON metadata file (kind, lookback, ...)."""
    d = model_dir(cfg)
    model.save(d / f"{name}.keras")
    (d / f"{name}.json").write_text(json.dumps(meta))


def load_model(cfg: dict, name: str) -> tuple[keras.Model, dict]:
    d = model_dir(cfg)
    return keras.models.load_model(d / f"{name}.keras"), json.loads((d / f"{name}.json").read_text())
