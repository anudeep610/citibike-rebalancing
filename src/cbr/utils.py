"""Small shared helpers: seeding, logging and great-circle distance."""
from __future__ import annotations

import logging
import random

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def seed_everything(seed: int) -> None:
    """Seed ``random``, ``numpy`` and TensorFlow (if installed) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras

        keras.utils.set_random_seed(seed)  # seeds python, numpy and TF together
    except ImportError:  # data scripts do not need TensorFlow
        pass


def get_logger(name: str) -> logging.Logger:
    """Return a logger that prints timestamped lines to stdout (captured by jobs.py)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between points given in degrees.

    All arguments may be scalars or numpy arrays; they broadcast against each other.
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))
