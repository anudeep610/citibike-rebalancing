"""Phase 8: python scripts/08_train_reinforce.py --source best --seed 0 [--quick]"""
import argparse

from cbr.config import load_config
from cbr.rl.reinforce import train

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="best")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
cfg = load_config()
out = cfg["paths"]["artifacts"] / "models" / "reinforce" / (f"{a.source}_seed{a.seed}" + ("_quick" if a.quick else ""))
train(cfg, a.source, a.seed, out, a.quick)
