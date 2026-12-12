"""Demo app: forecasts, rebalancing simulator and stress-test results. Loads saved models/results only (no training).

Run from the repo root:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from cbr.config import load_config
from cbr.data.splits import dates_in_split

cfg = load_config()
REP = cfg["paths"]["reports"]
st.set_page_config(page_title="Citi Bike rebalancing", layout="wide")


@st.cache_data
def table(name: str) -> pd.DataFrame | None:
    p = REP / "tables" / name
    return pd.read_csv(p) if p.exists() else None


def figure(name: str):
    p = REP / "figures" / name
    if p.exists():
        # Inline the PNG: the media endpoint of some Streamlit versions fails to serve files.
        b64 = base64.b64encode(p.read_bytes()).decode()
        st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:100%">', unsafe_allow_html=True)
    else:
        st.info(f"{name} not generated yet")


@st.cache_data
def stations() -> pd.DataFrame:
    s = pd.read_parquet(cfg["paths"]["processed"] / "stations.parquet")
    return s[s["sim_index"] >= 0].sort_values("sim_index").reset_index(drop=True)


@st.cache_data
def zones() -> pd.DataFrame:
    return pd.read_parquet(cfg["paths"]["processed"] / "zones.parquet")


@st.cache_resource
def get_env(split: str, source: str):
    from cbr.sim.env import RebalancingEnv
    return RebalancingEnv(split, source, cfg, random_start=False)


@st.cache_resource
def get_policy(kind: str, source: str, seed: int, split: str):
    from cbr.rl.agents import load_policy
    return load_policy(kind, source, seed, cfg, get_env(split, source).static["zone_cap"])


page = st.sidebar.radio("Page", ["Overview", "Forecasts", "Rebalancing simulator", "Stress test", "Results"])

# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Forecast-driven bike rebalancing: CNN-LSTM forecasting and Deep Q-Learning for Citi Bike NYC")
    st.write("Commuter flows leave some stations empty and others full. Trucks move bikes between them, which is expensive. "
             "We **forecast** pickups and dropoffs per zone for the next 2 hours, and train **reinforcement-learning agents** to route one truck "
             "inside a simulator that replays real trips.")
    c1, c2 = st.columns(2)
    c1.markdown("**RQ1.** Does a more accurate forecaster make the rebalancing agent save more trips? Is the error on next-hour net flow a better predictor than standard MAE?")
    c2.markdown("**RQ2.** Do forecasters and agents trained on 2024 still work after congestion pricing began on 2025-01-05, inside vs outside the charged zone?")
    st.subheader("Course modules")
    st.table(pd.DataFrame({"Module": ["NN basics & TensorFlow", "DNNs & tuning", "RNNs", "RL", "CNN + hybrid"],
                           "Implemented": ["Single layer and MLP; activation/loss/learning-rate grid", "KerasTuner Hyperband, dropout, L2, early stopping",
                                           "SimpleRNN vs LSTM vs GRU; lookback 24 vs 96", "Simulator MDP; tabular Q; DQN (Double)",
                                           "CNN-LSTM on city grid images; forecasts feed the agents"]}))
    st.subheader("Headline numbers (rl_test)")
    e1 = table("rl_e1_summary.csv")
    if e1 is not None:
        show = e1[e1["policy"].isin(["noop", "greedy", "dqn", "tabular"])][["policy", "source", "trips_saved_vs_noop_mean", "trips_saved_vs_noop_seed_sd", "served_rate_mean", "truck_km_mean"]]
        st.dataframe(show.round(3), width="stretch")
    else:
        st.info("Results not generated yet.")

# ---------------------------------------------------------------- Forecasts
elif page == "Forecasts":
    st.title("Forecasts")
    dates = [str(d) for d in dates_in_split("rl_test", cfg)]
    d = st.selectbox("Test date", dates)
    z = st.selectbox("Zone", list(range(20)), index=10)
    fdir = cfg["paths"]["artifacts"] / "forecasts"
    # hidden duplicates: perfect = the actual line, best = a copy of the dnn file
    avail = [p.stem for p in sorted(fdir.glob("*.npz")) if p.stem not in ("none", "perfect", "best")]
    models = st.multiselect("Models", avail, default=[m for m in ("seasonal_naive", "dnn") if m in avail])
    flows = np.load(cfg["paths"]["processed"] / "zone_flows.npy", mmap_mode="r")
    base = (pd.Timestamp(d) - pd.Timestamp(f"{cfg['data']['year']}-01-01")).days * 48 + 12
    hours = [f"{(12 + k) // 2:02d}:{'30' if (12 + k) % 2 else '00'}" for k in range(36)]
    truth_all = {dr: np.array([flows[base + k, :, dr] for k in range(36)]) for dr in (0, 1)}  # (36, 20) per direction
    maes = []
    for direction, name in ((0, "pickups"), (1, "dropoffs")):
        actual = truth_all[direction][:, z]
        chart = pd.DataFrame({"actual": actual}, index=hours)
        for m in models:
            with np.load(fdir / f"{m}.npz") as f:
                i = list(f["dates"]).index(d)
                pred = f["pred"][i, :, 0, :, direction]  # one-step-ahead (h = 0) forecast issued at each step, (36, 20)
            chart[m] = pred[:, z]
            maes.append({"model": m, "direction": name, "MAE (all 20 zones)": float(np.abs(pred - truth_all[direction]).mean())})
        st.subheader(f"Zone {z} {name}")
        st.line_chart(chart)
    if maes:
        st.subheader("MAE that day (one-step-ahead, all zones)")
        st.dataframe(pd.DataFrame(maes).round(2), width="stretch")

# ---------------------------------------------------------------- Simulator
elif page == "Rebalancing simulator":
    st.title("Rebalancing simulator")
    c = st.columns(5)
    split = c[0].selectbox("Days from", ["rl_test", "shift_post"])
    date = c[0].selectbox("Date", [str(d) for d in dates_in_split(split, cfg)])
    kind = c[1].selectbox("Policy", ["noop", "greedy", "dqn", "tabular"])
    source = c[2].selectbox("Forecast source", ["none", "best", "perfect"], index=1)
    n_trucks = c[3].slider("Trucks", 1, 3, 1)
    fill = c[4].slider("Initial fill", 0.3, 0.7, float(cfg["sim"]["init_fill_eval"]), 0.05)
    if st.button("Run"):
        from cbr.rl.evaluate import flatten_metrics
        from cbr.sim.multi import run_episode_multi
        try:
            env = get_env(split, source)
            policy = get_policy(kind, source, 0, split)
        except Exception as e:  # noqa: BLE001 - e.g. agent for this source was not trained
            st.error(f"Cannot load this combination: {e}")
            st.stop()
        opts = {"date": date, "init_fill": fill, "start_zone": cfg["sim"]["eval_start_zone"]}
        if n_trucks > 1:
            m = run_episode_multi(policy, env, n_trucks, opts)
        else:
            obs, _ = env.reset(seed=0, options=opts)
            done = False
            while not done:
                obs, _, done, _, _ = env.step(policy.act(obs, env.action_masks()))
            m = env.episode_metrics()
        st.session_state["run"] = {"metrics": m, "bikes": np.array(env.history["bikes"]), "noop_lost": env.noop["counters"][:, 1].cumsum(),
                                   "lost": np.array(env.history["lost_cum"]), "truck": env.history["truck_zone"], "cap": env.static["cap"]}
    run = st.session_state.get("run")
    if run:
        m = run["metrics"]
        k = st.columns(4)
        k[0].metric("Served rate", f"{m['served_rate']:.3%}")
        k[1].metric("Lost pickups", m["lost"], delta=-m["trips_saved_vs_noop"], delta_color="inverse")
        k[2].metric("Trips saved vs no-op", m["trips_saved_vs_noop"])
        k[3].metric("Truck km", f"{m['truck_km']:.1f}")
        step = st.slider("Step (30 min, from 06:00)", 1, 36, 36)
        s = stations().copy()
        b, cap = run["bikes"][step - 1], run["cap"]
        s["color"] = [[220, 50, 50] if x == 0 else ([40, 90, 220] if x == cap_ else [40, 170, 80]) for x, cap_ in zip(b, cap)]
        s["bikes"], s["capacity"] = b, cap
        layers = [pdk.Layer("ScatterplotLayer", s, get_position="[lon, lat]", get_fill_color="color", get_radius=45, pickable=True)]
        z = zones().set_index("zone")
        path = []
        for t in run["truck"][:step]:
            zi = t[0] if isinstance(t, list) else t
            path.append([float(z.loc[zi, "centroid_lon"]), float(z.loc[zi, "centroid_lat"])])
        if len(path) > 1:
            layers.append(pdk.Layer("PathLayer", pd.DataFrame({"path": [path]}), get_path="path", get_color=[0, 0, 0], width_min_pixels=3))
        if path:
            layers.append(pdk.Layer("ScatterplotLayer", pd.DataFrame({"lon": [path[-1][0]], "lat": [path[-1][1]]}), get_position="[lon, lat]", get_fill_color=[0, 0, 0], get_radius=140))
        st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=40.77, longitude=-73.97, zoom=11.2),
                                 map_provider="carto", map_style="light", tooltip={"text": "{name}\n{bikes} / {capacity} bikes"}))
        st.caption("Red = empty, blue = full, green = otherwise. Black line = truck path (zone centroids).")
        st.line_chart(pd.DataFrame({"this policy": run["lost"], "no-op": run["noop_lost"]}, index=range(1, 37)))
        st.caption("Cumulative lost pickups vs no rebalancing.")

# ---------------------------------------------------------------- Stress test
elif page == "Stress test":
    st.title("Congestion-pricing stress test (RQ2)")
    st.write("New York's congestion pricing started on **2025-01-05** (Manhattan south of about 60th Street). We compare zones inside the charged "
             "area with zones outside it, before (Nov-Dec 2024) and after (Jan-Feb 2025). A *difference-in-differences* estimate asks: did the inside "
             "change more than the outside change? Shared seasonality cancels out. The boundary is approximate, and the models were never trained on 2025.")
    for f in ("shift_zones_map.png", "shift_daily_pickups.png", "shift_forecast_wape.png", "shift_rl_served.png"):
        figure(f)
    t = table("shift_stats.csv")
    if t is not None:
        st.dataframe(t.round(4), width="stretch")

# ---------------------------------------------------------------- Results
else:
    st.title("Results")
    for name in ("forecast_results_test.csv", "rl_e1_summary.csv", "rl_forecast_value.csv", "rl_stats.csv"):
        t = table(name)
        if t is not None:
            st.subheader(name)
            st.dataframe(t.round(3), width="stretch")
    for f in ("rl_learning_curves.png", "rl_trips_saved_box.png", "rl_forecast_value.png", "rl_mae_vs_trips_saved.png", "rl_fleet.png", "rl_initfill.png"):
        figure(f)
