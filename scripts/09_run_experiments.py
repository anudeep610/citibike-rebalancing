"""Phase 9: python scripts/09_run_experiments.py --exp E1|E2|E3|E4|E5 [--force].

Every experiment writes per-day CSVs and summary tables to reports/tables/. All evaluations use the
protocol init fill = sim.init_fill_eval (0.3, user-approved), start zone = sim.eval_start_zone, 1 truck.
"""
import argparse

import numpy as np
import pandas as pd

from cbr.analysis import forecast_value as fv
from cbr.analysis import shift as sh
from cbr.analysis import stats as st
from cbr.config import load_config
from cbr.data.splits import dates_in_split, rl_split_of
from cbr.rl.agents import load_policy
from cbr.rl.evaluate import evaluate_policy
from cbr.sim.env import RebalancingEnv

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True, choices=["E1", "E2", "E3", "E4", "E5"])
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
cfg = load_config()
tab = cfg["paths"]["reports"] / "tables"
seeds = cfg["rl"]["seeds"]
GREEDY_SOURCES = ["none", "seasonal_naive", "mlp", "dnn", "rnn_best", "cnn_lstm", "perfect"]
METRIC_COLS = ["trips_saved_vs_noop", "episode_return", "served_rate", "lost", "truck_km", "bikes_moved",
               "empty_station_hours", "full_station_hours", "trips_saved_per_km"]
_envs: dict = {}


def get_env(split, source):
    if (split, source) not in _envs:
        _envs[(split, source)] = RebalancingEnv(split, source, cfg, random_start=False)
    return _envs[(split, source)]


def have(kind, source, seed):
    d = {"dqn": "dqn", "tabular": "tabular", "reinforce": "reinforce"}.get(kind)
    return d is None or (cfg["paths"]["artifacts"] / "models" / d / f"{source}_seed{seed}").exists()


def run(specs, split, init_fill=None, n_trucks=1, dates=None, extra=None):
    """Evaluate (kind, source, seed) specs on a split; returns a per-day DataFrame."""
    out = []
    for kind, source, seed in specs:
        if not have(kind, source, seed):
            print("skip (not trained):", kind, source, seed)
            continue
        env = get_env(split, source)
        pol = load_policy(kind, source, seed, cfg, env.static["zone_cap"])
        df = evaluate_policy(pol, split, source, init_fill=init_fill, n_trucks=n_trucks, dates=dates, cfg=cfg, env=env)
        df.insert(0, "seed", seed); df.insert(0, "source", source); df.insert(0, "policy", kind)
        for k, v in (extra or {}).items():
            df[k] = v
        df["trips_saved_per_km"] = df["trips_saved_vs_noop"] / df["truck_km"].replace(0, np.nan)
        out.append(df)
        print(kind, source, seed, split, round(df["trips_saved_vs_noop"].mean(), 2), flush=True)
    return pd.concat(out)


def main_specs():
    s = [("noop", "none", 0), ("random", "none", 0)]
    s += [("greedy", src, 0) for src in GREEDY_SOURCES + ["best"]]  # "best" = a copy of the dnn forecasts; used by the tests and E2-E5
    s += [("dqn", src, sd) for src in ("none", "best", "perfect") for sd in seeds]
    s += [("tabular", "best", sd) for sd in seeds] + [("reinforce", "best", sd) for sd in seeds]
    return s


def summarize(df, group):
    """Mean over days per seed, then mean and sd over seeds."""
    parts = [st.mean_sd_over_seeds(df, group, m) for m in METRIC_COLS if m in df]
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=group)
    return out


def cached(name, fn):
    path = tab / name
    if path.exists() and not args.force:
        print("cached:", name)
        return pd.read_csv(path)
    df = fn()
    df.to_csv(path, index=False)
    return df


test_dates = [str(d) for d in dates_in_split("rl_test", cfg)]

if args.exp in ("E1", "E4"):
    days = cached("rl_e1_days.csv", lambda: run(main_specs(), "rl_test"))
    if args.exp == "E1":
        summ = summarize(days, ["policy", "source"])
        summ.to_csv(tab / "rl_e1_summary.csv", index=False)
        # forecast value table: errors at decision times vs trips saved per day
        rows = []
        for src in GREEDY_SOURCES:
            e = fv.errors_for_source(cfg, src, test_dates)
            g = summ[(summ["policy"] == "greedy") & (summ["source"] == src)]["trips_saved_vs_noop_mean"].iloc[0]
            d = summ[(summ["policy"] == "dqn") & (summ["source"] == src)]["trips_saved_vs_noop_mean"]
            rows.append({"source": src, **e, "greedy_trips_saved": g, "dqn_trips_saved": d.iloc[0] if len(d) else np.nan})
        fvt = pd.DataFrame(rows)
        fvt.to_csv(tab / "rl_forecast_value.csv", index=False)
        sp = []
        for col in ("MAE", "decision_MAE"):
            sp.append({"error_metric": col, "versus": "greedy_trips_saved", **st.spearman(fvt[col], fvt["greedy_trips_saved"])})
        pd.DataFrame(sp).to_csv(tab / "rl_forecast_value_spearman.csv", index=False)
        # Wilcoxon tests on per-day trips saved (each day averaged over seeds)
        pday = days.groupby(["policy", "source", "date"])["trips_saved_vs_noop"].mean().reset_index()
        get = lambda p, s: pday[(pday["policy"] == p) & (pday["source"] == s)].sort_values("date")["trips_saved_vs_noop"].to_numpy()
        tests = [("dqn best", "greedy best", get("dqn", "best"), get("greedy", "best")),
                 ("dqn best", "dqn none", get("dqn", "best"), get("dqn", "none")),
                 ("dqn perfect", "dqn best", get("dqn", "perfect"), get("dqn", "best"))]
        pd.DataFrame([{"a": a, "b": b, **st.paired_wilcoxon(x, y)} for a, b, x, y in tests if len(x) and len(y)]).to_csv(tab / "rl_stats.csv", index=False)
    else:  # E4: weather split of the rl_test days
        rain = fv.daily_precip(cfg, test_dates)
        wet = {d for d, p in zip(test_dates, rain.to_numpy()) if p >= cfg["rl"]["rainy_day_threshold_mm"]}
        days["weather"] = np.where(days["date"].isin(wet), "rainy", "dry")
        summ = summarize(days, ["policy", "source", "weather"])
        rows = []
        for w, ds in (("rainy", sorted(wet)), ("dry", sorted(set(test_dates) - wet))):
            for src in GREEDY_SOURCES:
                rows.append({"weather": w, "source": src, "n_days": len(ds), **fv.errors_for_source(cfg, src, ds)})
        summ.to_csv(tab / "rl_e4_weather.csv", index=False)
        pd.DataFrame(rows).to_csv(tab / "rl_e4_forecast_errors.csv", index=False)

if args.exp == "E2":
    specs = [("greedy", "best", 0)] + [("dqn", "best", sd) for sd in seeds]
    days = cached("rl_e2_fleet_days.csv", lambda: pd.concat([run(specs, "rl_test", n_trucks=n, extra={"n_trucks": n}) for n in (1, 2, 3)]))
    summarize(days, ["policy", "source", "n_trucks"]).to_csv(tab / "rl_e2_fleet.csv", index=False)

if args.exp == "E3":
    specs = [("noop", "none", 0), ("greedy", "best", 0)] + [("dqn", "best", sd) for sd in seeds]
    days = cached("rl_e3_initfill_days.csv", lambda: pd.concat([run(specs, "rl_test", init_fill=f, extra={"init_fill": f}) for f in (0.3, 0.5, 0.7)]))
    summarize(days, ["policy", "source", "init_fill"]).to_csv(tab / "rl_e3_initfill.csv", index=False)

if args.exp == "E5":
    reps, seed0 = cfg["shift"]["bootstrap_reps"], cfg["project"]["seed"]
    # 1) demand shift
    ratio, dd = sh.demand_shift(cfg)
    ratio.to_csv(tab / "shift_demand_ratio.csv", index=False)
    d = sh.daily_region_pickups(cfg)
    d.to_csv(tab / "shift_daily_pickups.csv", index_label="date")
    # 2) forecast robustness
    wape, fdid = sh.forecast_robustness(cfg)
    wape.to_csv(tab / "shift_forecast_wape.csv", index=False)
    # 3) RL robustness (NoOp, Greedy(best), DQN(best) x seeds) on shift_pre and shift_post
    specs = [("noop", "none", 0), ("greedy", "best", 0)] + [("dqn", "best", sd) for sd in seeds]
    pre = cached("shift_rl_pre_days.csv", lambda: run(specs, "shift_pre"))
    post = cached("shift_rl_post_days.csv", lambda: run(specs, "shift_post"))
    rz = sh.region_zones(cfg)
    pre_dates = [str(x) for x in dates_in_split("shift_pre", cfg)]
    post_dates = [str(x) for x in dates_in_split("shift_post", cfg)]
    pre_test = [x for x in pre_dates if rl_split_of(x, cfg) == "rl_test"]
    reg_rows, did_rows = [], []
    for (kind, source), _ in pre.groupby(["policy", "source"]):
        def reg(df, period):
            m = df[(df["policy"] == kind) & (df["source"] == source)].groupby("date").mean(numeric_only=True).reset_index()  # average over seeds
            r = sh.region_rl_daily(m, rz)
            r["period"] = period
            return r
        r_pre, r_post = reg(pre, "pre"), reg(post, "post")
        both = pd.concat([r_pre, r_post])
        both.insert(0, "source", source); both.insert(0, "policy", kind)
        reg_rows.append(both.groupby(["policy", "source", "period", "region"])[["served_rate", "trips_saved"]].mean().reset_index())
        daily = pd.concat([r_pre, r_post])
        for metric in ("served_rate", "trips_saved"):
            for label, pdates in (("all_pre_days", pre_dates), ("rl_test_pre_days_only", pre_test)):
                did_rows.append({"policy": kind, "source": source, "pre_set": label,
                                 **sh.rl_did(daily, pdates, post_dates, metric, reps, seed0)})
    pd.concat(reg_rows).to_csv(tab / "shift_rl_region.csv", index=False)
    stats_df = pd.concat([dd.assign(model="-", section="demand"), fdid.assign(section="forecast"),
                          pd.DataFrame(did_rows).assign(section="rl")], ignore_index=True)
    stats_df.to_csv(tab / "shift_stats.csv", index=False)
    print(stats_df.round(4).to_string())
print("done", args.exp)
