"""Phase 3, task 1+2: zones, sim_static.npz, congestion-zone labels and the two maps."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbr.config import load_config
from cbr.data.zones import build_sim_static, build_zones, crz_labels

cfg = load_config()
proc, figs = cfg["paths"]["processed"], cfg["paths"]["reports"] / "figures"
st = pd.read_parquet(proc / "stations.parquet").drop(columns=["zone", "sim_index", "in_crz", "crz_border"], errors="ignore")
st, zones = build_zones(st, cfg)
st, zones = crz_labels(st, zones, cfg)
np.savez(proc / "sim_static.npz", **build_sim_static(st, zones, cfg))
zones["region"] = zones["region"].astype(str)
print(zones.to_string())
assert (zones["n_stations"] >= 10).all(), "a zone has fewer than 10 stations"
print("regions:", zones["region"].value_counts().to_dict())

fig, ax = plt.subplots(figsize=(6, 9))
man = st[st["is_manhattan"]]
sc = ax.scatter(man["lon"], man["lat"], c=man["zone"], cmap="tab20", s=8)
for _, r in zones.iterrows():
    ax.annotate(int(r["zone"]), (r["centroid_lon"], r["centroid_lat"]), fontsize=9, weight="bold")
ax.set_title("20 zones (0 = south)"); fig.savefig(figs / "zones_map.png", dpi=130, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 9))
col = man["zone"].map(zones.set_index("zone")["region"]).map({"crz": "tab:red", "outside": "tab:blue", "mixed": "tab:gray"})
ax.scatter(man["lon"], man["lat"], c=col, s=8)
(la1, lo1), (la2, lo2) = cfg["shift"]["crz_line"]
ax.plot([lo1, lo2], [la1, la2], "k--", label="approx. 60th St line")
ax.set_title("Zone region (red = congestion zone, blue = outside, gray = mixed)"); ax.legend()
fig.savefig(figs / "shift_zones_map.png", dpi=130, bbox_inches="tight")

st.to_parquet(proc / "stations.parquet", index=False)
zones.to_parquet(proc / "zones.parquet", index=False)
zones.to_csv(cfg["paths"]["reports"] / "tables" / "zones.csv", index=False)
