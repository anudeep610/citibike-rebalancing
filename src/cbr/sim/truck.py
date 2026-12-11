"""Truck actions and the action mask.

Action indices: 0 = no-op; 1..Z = PICKUP at zone a-1; Z+1..2Z = DROPOFF at zone a-Z-1.
"""
from __future__ import annotations

import numpy as np
from numba import njit


def decode(a: int, n_zones: int) -> tuple[str, int]:
    """Action index -> ('noop'|'pickup'|'dropoff', zone)."""
    if a == 0:
        return "noop", -1
    if a <= n_zones:
        return "pickup", a - 1
    return "dropoff", a - n_zones - 1


@njit(cache=True)
def _pickup(bikes, cap, lo, hi, load, truck_cap, per_action, min_fill):
    """Take bikes from the fullest station of [lo, hi) while it is above ``min_fill``. Returns (load, moved)."""
    moved = 0
    while moved < per_action and load < truck_cap:
        best, best_fill = -1, -1.0
        for s in range(lo, hi):
            f = bikes[s] / cap[s]
            if f > best_fill:
                best, best_fill = s, f
        if best_fill <= min_fill:
            break
        bikes[best] -= 1
        load += 1
        moved += 1
    return load, moved


@njit(cache=True)
def _dropoff(bikes, cap, lo, hi, load, per_action, max_fill):
    """Put bikes into the emptiest station of [lo, hi) while it is below ``max_fill``. Returns (load, moved)."""
    moved = 0
    while moved < per_action and load > 0:
        best, best_fill = -1, 2.0
        for s in range(lo, hi):
            f = bikes[s] / cap[s]
            if f < best_fill:
                best, best_fill = s, f
        if best_fill >= max_fill:
            break
        bikes[best] += 1
        load -= 1
        moved += 1
    return load, moved


def apply_truck_action(a: int, bikes: np.ndarray, truck_zone: int, truck_load: int, static: dict, sim: dict):
    """Apply action ``a`` (mutates ``bikes``). Returns (new_zone, new_load, km, moved)."""
    z_n = len(static["zone_cap"])
    op, z = decode(a, z_n)
    if op == "noop":
        return truck_zone, truck_load, 0.0, 0
    km = float(static["zone_dist_km"][truck_zone, z])
    lo, hi = int(static["zone_ptr"][z]), int(static["zone_ptr"][z + 1])
    if op == "pickup":
        load, moved = _pickup(bikes, static["cap"], lo, hi, truck_load, sim["truck_capacity"], sim["bikes_per_action"], sim["pickup_min_fill"])
    else:
        load, moved = _dropoff(bikes, static["cap"], lo, hi, truck_load, sim["bikes_per_action"], sim["dropoff_max_fill"])
    return z, load, km, moved


def compute_action_mask(bikes: np.ndarray, truck_zone: int, truck_load: int, static: dict, sim: dict, slot_minutes: int) -> np.ndarray:
    """Boolean mask over the 1 + 2Z actions."""
    z_n = len(static["zone_cap"])
    ptr = static["zone_ptr"][:-1]
    fill = bikes / static["cap"]
    reach = static["zone_dist_km"][truck_zone] <= sim["truck_speed_kmh"] * slot_minutes / 60.0
    can_pick = reach & (truck_load < sim["truck_capacity"]) & (np.maximum.reduceat(fill, ptr) > sim["pickup_min_fill"])
    can_drop = reach & (truck_load > 0) & (np.minimum.reduceat(fill, ptr) < sim["dropoff_max_fill"])
    mask = np.empty(1 + 2 * z_n, dtype=bool)
    mask[0], mask[1:z_n + 1], mask[z_n + 1:] = True, can_pick, can_drop
    return mask
