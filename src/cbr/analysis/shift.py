"""E5: congestion-pricing stress test analysis. Regions: crz vs outside; mixed zones are excluded."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cbr.analysis.stats import bootstrap_ci
from cbr.data.splits import dates_in_split


def region_zones(cfg: dict) -> dict[str, list[int]]:
    """Zones per region ('crz', 'outside'); mixed zones are left out."""
    z = pd.read_parquet(cfg["paths"]["processed"] / "zones.parquet")
    return {r: z.loc[z["region"] == r, "zone"].astype(int).tolist() for r in ("crz", "outside")}


def daily_region_pickups(cfg: dict) -> pd.DataFrame:
    """Daily Manhattan pickups per region on the stress-test timeline (Oct 2024 - Feb 2025)."""
    flows = np.load(cfg["paths"]["processed"] / "shift" / "zone_flows.npy")
    days = pd.date_range(cfg["shift"]["timeline"][0], periods=flows.shape[0] // 48)
    daily = flows[:, :, 0].reshape(-1, 48, flows.shape[1]).sum(axis=1)  # (days, Z)
    rz = region_zones(cfg)
    return pd.DataFrame({r: daily[:, zs].sum(axis=1) for r, zs in rz.items()}, index=days)


def demand_shift(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Post/pre ratio per region and the DiD of mean log daily pickups (crz minus outside) with a bootstrap CI."""
    d = daily_region_pickups(cfg)
    pre = d.loc[pd.to_datetime([str(x) for x in dates_in_split("shift_forecast_pre", cfg)])]
    post = d.loc[pd.to_datetime([str(x) for x in dates_in_split("shift_forecast_post", cfg)])]
    ratio = pd.DataFrame({"region": ["crz", "outside"], "pre_mean_daily": [pre["crz"].mean(), pre["outside"].mean()],
                          "post_mean_daily": [post["crz"].mean(), post["outside"].mean()]})
    ratio["post_over_pre"] = ratio["post_mean_daily"] / ratio["pre_mean_daily"]
    lp, lq = np.log(pre.to_numpy()), np.log(post.to_numpy())
    fn = lambda i, j: (lq[j, 0].mean() - lp[i, 0].mean()) - (lq[j, 1].mean() - lp[i, 1].mean())
    est, lo, hi = bootstrap_ci(fn, len(pre), len(post), cfg["shift"]["bootstrap_reps"], cfg["project"]["seed"])
    return ratio, pd.DataFrame([{"quantity": "DiD of mean log daily pickups (crz - outside)", "estimate": est, "ci_low": lo, "ci_high": hi}])


def forecast_robustness(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """WAPE and skill per model x region x period, and the DiD of WAPE (crz minus outside, post minus pre)."""
    raw = pd.read_csv(cfg["paths"]["reports"] / "tables" / "forecast_shift_raw.csv")
    rz = region_zones(cfg)
    zr = {z: r for r, zs in rz.items() for z in zs}
    raw["region"] = raw["zone"].map(zr)
    raw = raw.dropna(subset=["region"])
    raw["day"] = raw["t"] // 48
    g = raw.groupby(["model", "period", "region", "day"])[["abs_err", "y_sum", "abs_err_naive"]].sum().reset_index()
    tot = g.groupby(["model", "period", "region"])[["abs_err", "y_sum", "abs_err_naive"]].sum()
    tot["WAPE"] = tot["abs_err"] / tot["y_sum"]
    tot["skill"] = 1 - tot["abs_err"] / tot["abs_err_naive"]
    out_rows = []
    for model, gm in g.groupby("model"):
        arr = {}
        for per in ("pre", "post"):
            for reg in ("crz", "outside"):
                s = gm[(gm["period"] == per) & (gm["region"] == reg)].sort_values("day")
                arr[(per, reg)] = s[["abs_err", "y_sum"]].to_numpy()
        n_pre, n_post = len(arr[("pre", "crz")]), len(arr[("post", "crz")])
        wape = lambda a, idx: a[idx, 0].sum() / a[idx, 1].sum()
        fn = lambda i, j: ((wape(arr[("post", "crz")], j) - wape(arr[("pre", "crz")], i))
                           - (wape(arr[("post", "outside")], j) - wape(arr[("pre", "outside")], i)))
        est, lo, hi = bootstrap_ci(fn, n_pre, n_post, cfg["shift"]["bootstrap_reps"], cfg["project"]["seed"])
        out_rows.append({"model": model, "quantity": "DiD of WAPE (crz - outside, post - pre)", "estimate": est, "ci_low": lo, "ci_high": hi})
    return tot.reset_index().drop(columns=["abs_err", "y_sum", "abs_err_naive"]), pd.DataFrame(out_rows)


def region_rl_daily(days: pd.DataFrame, rz: dict[str, list[int]]) -> pd.DataFrame:
    """Per day and region: served rate and trips saved vs no-op, from the per-zone counter columns."""
    rows = []
    for reg, zs in rz.items():
        att = days[[f"zone_attempts_{z}" for z in zs]].sum(axis=1)
        srv = days[[f"zone_served_{z}" for z in zs]].sum(axis=1)
        lost = days[[f"zone_lost_{z}" for z in zs]].sum(axis=1)
        lostn = days[[f"zone_lost_noop_{z}" for z in zs]].sum(axis=1)
        rows.append(pd.DataFrame({"date": days["date"].to_numpy(), "region": reg, "served_rate": (srv / att).to_numpy(),
                                  "trips_saved": (lostn - lost).to_numpy()}))
    return pd.concat(rows)


def rl_did(daily: pd.DataFrame, pre_dates: list[str], post_dates: list[str], metric: str, reps: int, seed: int) -> dict:
    """DiD (crz minus outside, post minus pre) of a per-day region metric with a bootstrap CI over days."""
    def mat(dates):
        p = daily[daily["date"].isin(dates)].pivot(index="date", columns="region", values=metric).sort_index()
        return p[["crz", "outside"]].to_numpy()
    a, b = mat(pre_dates), mat(post_dates)
    fn = lambda i, j: (b[j, 0].mean() - a[i, 0].mean()) - (b[j, 1].mean() - a[i, 1].mean())
    est, lo, hi = bootstrap_ci(fn, len(a), len(b), reps, seed)
    return {"metric": metric, "n_pre": len(a), "n_post": len(b), "estimate": est, "ci_low": lo, "ci_high": hi}
