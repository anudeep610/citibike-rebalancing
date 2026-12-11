"""Phase 6: python scripts/06_train_tabular_q.py --source perfect --seed 0 [--quick]"""
import argparse

from cbr.config import load_config
from cbr.rl.tabular_q import train
from cbr.utils import seed_everything

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
cfg = load_config()
seed_everything(a.seed)
out = cfg["paths"]["artifacts"] / "models" / "tabular" / (f"{a.source}_seed{a.seed}" + ("_quick" if a.quick else ""))
if (out / "Q.npy").exists() and not a.force:
    print("exists, skipping", out)
else:
    train(cfg, a.source, a.seed, out, a.quick)
