"""Phase 3, task 8: exploratory figures (reports/figures/eda_*.png) and tables (reports/tables/eda_*.csv)."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbr.config import load_config

cfg = load_config()
proc, interim = cfg["paths"]["processed"], cfg["paths"]["interim"]
figs, tabs = cfg["paths"]["reports"] / "figures", cfg["paths"]["reports"] / "tables"
y = cfg["data"]["year"]
st = pd.read_parquet(proc / "stations.parquet")
slots = pd.read_parquet(proc / "slots.parquet")
flows = np.load(proc / "zone_flows.npy").astype(float)  # (T, Z, 2)
Z = flows.shape[1]

# 1) daily trips: all NYC (cleaned trips, any station) vs Manhattan pickups, and daily precipitation
all_daily = []
for m in range(1, 13):
    t = pd.read_parquet(interim / f"trips_{y}-{m:02d}.parquet", columns=["started_at"])
    all_daily.append(t["started_at"].dt.normalize().value_counts())
all_daily = pd.concat(all_daily).sort_index()
slots["pick"] = flows[:, :, 0].sum(1)
slots["drop"] = flows[:, :, 1].sum(1)
daily = slots.groupby("date").agg(manhattan_pickups=("pick", "sum"), precip_mm=("precip_mm", "sum"), temp_c=("temp_c", "mean"))
daily["precip_mm"] /= 2  # two half-hour slots share each hourly value, so halve the sum
daily["all_trips"] = all_daily.reindex(daily.index).fillna(0).to_numpy()
daily.to_csv(tabs / "eda_daily.csv")
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(daily.index, daily["all_trips"], label="all trips"); ax.plot(daily.index, daily["manhattan_pickups"], label="Manhattan pickups")
ax.set_ylabel("trips per day"); ax.legend(loc="upper left")
ax2 = ax.twinx(); ax2.bar(daily.index, daily["precip_mm"], color="tab:blue", alpha=0.3); ax2.set_ylabel("precip (mm/day)")
fig.savefig(figs / "eda_daily_trips.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 2) average weekday vs weekend pickup profile by slot of day
wk = np.where(slots["is_weekend"] | slots["is_holiday"], "weekend/holiday", "weekday")
prof = slots.groupby([wk, "slot_of_day"])["pick"].mean().unstack(0)
prof.to_csv(tabs / "eda_profile_slot.csv")
fig, ax = plt.subplots(figsize=(8, 4)); prof.plot(ax=ax); ax.set_xlabel("slot of day (30 min)"); ax.set_ylabel("mean Manhattan pickups per slot")
fig.savefig(figs / "eda_profile_weekday_weekend.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 3) weekday morning-peak (07:00-10:00) net flow per station (needs per-station counts, one month at a time)
sidx = st[st["is_manhattan"]].set_index("station_id")
net = pd.Series(0.0, index=sidx.index)
n_days = 0
for m in range(1, 13):
    t = pd.read_parquet(interim / f"trips_{y}-{m:02d}.parquet", columns=["started_at", "ended_at", "start_station_id", "end_station_id"])
    wd = lambda s: (s.dt.dayofweek < 5) & (s.dt.hour >= 7) & (s.dt.hour < 10)
    net = net.add(t.loc[wd(t["ended_at"]), "end_station_id"].value_counts().reindex(net.index).fillna(0), fill_value=0)
    net = net.sub(t.loc[wd(t["started_at"]), "start_station_id"].value_counts().reindex(net.index).fillna(0), fill_value=0)
n_wd = int(((slots["dow"] < 5) & ~slots["is_holiday"]).sum() / 48)
net = net / n_wd
out = sidx.assign(net_morning_per_day=net)[["name", "lat", "lon", "zone", "net_morning_per_day"]]
out.to_csv(tabs / "eda_morning_net_station.csv")
fig, ax = plt.subplots(figsize=(6, 9))
lim = np.percentile(np.abs(out["net_morning_per_day"]), 98)
sc = ax.scatter(out["lon"], out["lat"], c=out["net_morning_per_day"], cmap="coolwarm", vmin=-lim, vmax=lim, s=12)
plt.colorbar(sc, label="net inflow (dropoffs - pickups) per weekday, 07-10h"); ax.set_title("Weekday morning net flow")
fig.savefig(figs / "eda_morning_net_map.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 4) heatmap of average net flow by zone x hour of day
netz = flows[:, :, 1] - flows[:, :, 0]
hour = (slots["slot_of_day"] // 2).to_numpy()
heat = np.array([[netz[hour == h, z].mean() * 2 for h in range(24)] for z in range(Z)])  # per hour = 2 slots
pd.DataFrame(heat, columns=range(24)).to_csv(tabs / "eda_zone_hour_net.csv", index_label="zone")
fig, ax = plt.subplots(figsize=(9, 6)); v = np.abs(heat).max()
im = ax.imshow(heat, aspect="auto", cmap="coolwarm", vmin=-v, vmax=v, origin="lower")
ax.set_xlabel("hour of day"); ax.set_ylabel("zone (0 = south)"); plt.colorbar(im, label="mean net inflow per hour")
fig.savefig(figs / "eda_zone_hour_heatmap.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 5) daily trips vs precipitation and temperature, with correlations
corr = daily[["manhattan_pickups", "precip_mm", "temp_c"]].corr()
corr.to_csv(tabs / "eda_weather_corr.csv")
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].scatter(daily["precip_mm"], daily["manhattan_pickups"], s=8); axs[0].set_xlabel("precip mm/day")
axs[0].set_title(f"r = {corr.loc['manhattan_pickups', 'precip_mm']:.2f}")
axs[1].scatter(daily["temp_c"], daily["manhattan_pickups"], s=8); axs[1].set_xlabel("mean temp C")
axs[1].set_title(f"r = {corr.loc['manhattan_pickups', 'temp_c']:.2f}")
fig.savefig(figs / "eda_weather_scatter.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 6) member vs casual share by hour
parts = []
for m in range(1, 13):
    t = pd.read_parquet(interim / f"trips_{y}-{m:02d}.parquet", columns=["started_at", "member_casual"])
    parts.append(t.groupby([t["started_at"].dt.hour, "member_casual"], observed=True).size())
mc = pd.concat(parts).groupby(level=[0, 1]).sum().unstack(1)
share = mc.div(mc.sum(1), axis=0); share.to_csv(tabs / "eda_member_share_hour.csv")
fig, ax = plt.subplots(figsize=(8, 4)); share.plot(ax=ax, kind="bar", stacked=True, width=0.9); ax.set_xlabel("hour of day"); ax.set_ylabel("share of trips")
fig.savefig(figs / "eda_member_casual_hour.png", dpi=130, bbox_inches="tight"); plt.close(fig)
print("eda done")
