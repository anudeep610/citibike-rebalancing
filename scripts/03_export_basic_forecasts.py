"""Phase 3, task 7: artifacts/forecasts/{none,perfect,seasonal_naive}.npz (+ shift/ for the post period)."""
import numpy as np
import pandas as pd

from cbr.config import load_config
from cbr.data.basic_forecasts import export_basic
from cbr.data.splits import dates_in_split

cfg = load_config()
proc, art = cfg["paths"]["processed"], cfg["paths"]["artifacts"] / "forecasts"
(art / "shift").mkdir(parents=True, exist_ok=True)
t = cfg["time"]


def write(flows, dates, origin, folder):
    idx = [(pd.Timestamp(d) - pd.Timestamp(origin)).days for d in dates]
    res = export_basic(flows, idx, t["episode_start_slot"], t["episode_steps"], cfg["forecast"]["seasonal_lag"])
    for name, pred in res.items():
        np.savez(folder / f"{name}.npz", dates=np.array([str(d) for d in dates]), pred=pred)
        print(folder.name, name, pred.shape)


rl_dates = sorted(d for s in ("rl_train", "rl_val", "rl_test") for d in dates_in_split(s, cfg))
write(np.load(proc / "zone_flows.npy"), rl_dates, f"{cfg['data']['year']}-01-01", art)
write(np.load(proc / "shift" / "zone_flows.npy"), dates_in_split("shift_post", cfg), cfg["shift"]["timeline"][0], art / "shift")
