"""Phase 7: python scripts/07_train_dqn.py --source none|best|perfect --seed 0 [--quick]"""
import argparse

from cbr.config import load_config
from cbr.rl.dqn import train

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
cfg = load_config()
out = cfg["paths"]["artifacts"] / "models" / "dqn" / (f"{a.source}_seed{a.seed}" + ("_quick" if a.quick else ""))
train(cfg, a.source, a.seed, out, a.quick)
