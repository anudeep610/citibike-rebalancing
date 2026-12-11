"""Configuration loading.

All tunable values live in ``configs/config.yaml``. Code reads them through
``load_config()`` and never hard-codes them.
"""
from __future__ import annotations

from pathlib import Path

import yaml

# repo root = two levels above src/cbr/config.py -> src -> repo
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config and return it as a nested dict.

    Args:
        path: optional path to a YAML file; defaults to ``configs/config.yaml``.

    Returns:
        Nested dict. Every entry under ``cfg["paths"]`` is converted to an
        absolute ``pathlib.Path`` resolved against the repo root.
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (REPO_ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg
