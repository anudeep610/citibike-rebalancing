"""Simulator core: rider behaviour for one 30-minute slot.

``process_slot`` is compiled with numba; ``process_slot_py`` is an independent pure-Python
implementation used in the tests to check the numba code.
"""
from __future__ import annotations

import numpy as np
from numba import njit

SERVED, LOST, WALKED, DOCKED, SHORT_REDIRECT, LONG_REDIRECT, OVERFLOW = range(7)
N_COUNTERS = 7
PICKUP, DROPOFF = 1, 0


@njit(cache=True)
def process_slot(ptr, slot_end_min, ev_time, ev_type, ev_station, ev_trip, bikes, cap, alive,
                walk_nbrs, all_sorted, zone_of, counters, zone_attempts, zone_served, zone_lost):
    """Process all events with time < slot_end_min, starting at event index ``ptr``. Returns the new ptr.

    Mutates ``bikes`` (N,), ``alive`` (n_trips,), ``counters`` (7,) and the per-zone arrays.
    """
    n_ev = len(ev_time)
    while ptr < n_ev and ev_time[ptr] < slot_end_min:
        s = ev_station[ptr]
        j = ev_trip[ptr]
        if ev_type[ptr] == PICKUP:
            zone_attempts[zone_of[s]] += 1
            if bikes[s] > 0:
                bikes[s] -= 1
                counters[SERVED] += 1
                zone_served[zone_of[s]] += 1
            else:
                found = False
                for q in range(walk_nbrs.shape[1]):
                    n = walk_nbrs[s, q]
                    if n == -1:
                        break
                    if bikes[n] > 0:
                        bikes[n] -= 1
                        counters[SERVED] += 1
                        counters[WALKED] += 1
                        zone_served[zone_of[s]] += 1
                        found = True
                        break
                if not found:
                    counters[LOST] += 1
                    zone_lost[zone_of[s]] += 1
                    alive[j] = False
        else:
            if alive[j]:
                if bikes[s] < cap[s]:
                    bikes[s] += 1
                    counters[DOCKED] += 1
                else:
                    done = False
                    for q in range(walk_nbrs.shape[1]):
                        n = walk_nbrs[s, q]
                        if n == -1:
                            break
                        if bikes[n] < cap[n]:
                            bikes[n] += 1
                            counters[SHORT_REDIRECT] += 1
                            done = True
                            break
                    if not done:
                        for q in range(all_sorted.shape[1]):
                            n = all_sorted[s, q]
                            if bikes[n] < cap[n]:
                                bikes[n] += 1
                                counters[LONG_REDIRECT] += 1
                                done = True
                                break
                        if not done:
                            counters[OVERFLOW] += 1
        ptr += 1
    return ptr


def process_slot_py(ptr, slot_end_min, ev, bikes, cap, alive, walk_nbrs, all_sorted, zone_of,
                    counters, zone_attempts, zone_served, zone_lost):
    """Pure-Python twin of ``process_slot`` (slow, written separately for testing). ``ev`` is the events dict."""
    while ptr < len(ev["time"]) and ev["time"][ptr] < slot_end_min:
        s, j, kind = int(ev["station"][ptr]), int(ev["trip"][ptr]), int(ev["type"][ptr])
        if kind == PICKUP:
            zone_attempts[zone_of[s]] += 1
            # candidate stations in order: own station, then walking neighbours (nearest first)
            cands = [s] + [int(n) for n in walk_nbrs[s] if n != -1]
            src = next((c for c in cands if bikes[c] > 0), None)
            if src is None:
                counters[LOST] += 1
                zone_lost[zone_of[s]] += 1
                alive[j] = False
            else:
                bikes[src] -= 1
                counters[SERVED] += 1
                zone_served[zone_of[s]] += 1
                if src != s:
                    counters[WALKED] += 1
        elif alive[j]:
            near = [int(n) for n in walk_nbrs[s] if n != -1]
            if bikes[s] < cap[s]:
                bikes[s] += 1
                counters[DOCKED] += 1
            elif any(bikes[n] < cap[n] for n in near):
                n = next(n for n in near if bikes[n] < cap[n])
                bikes[n] += 1
                counters[SHORT_REDIRECT] += 1
            elif any(bikes[int(n)] < cap[int(n)] for n in all_sorted[s]):
                n = int(next(n for n in all_sorted[s] if bikes[int(n)] < cap[int(n)]))
                bikes[n] += 1
                counters[LONG_REDIRECT] += 1
            else:
                counters[OVERFLOW] += 1
        ptr += 1
    return ptr


def penalty(counters: np.ndarray, rw: dict) -> float:
    """Weighted penalty of one slot's counters."""
    return (rw["w_lost_pickup"] * counters[LOST] + rw["w_walked_pickup"] * counters[WALKED]
            + rw["w_short_redirect"] * counters[SHORT_REDIRECT]
            + rw["w_long_redirect"] * (counters[LONG_REDIRECT] + counters[OVERFLOW]))


def run_noop_day(bikes0: np.ndarray, ev: dict, static: dict, n_trips: int, rw: dict,
                 start_min: int = 360, steps: int = 36, slot_minutes: int = 30) -> dict:
    """Simulate the whole day without any truck action (the counterfactual).

    Returns per-step ``counters`` (steps, 7), per-step ``penalty`` (steps,), per-zone totals and the
    ``bikes`` after every step (steps, N).
    """
    bikes = bikes0.copy()
    alive = np.ones(n_trips, dtype=np.bool_)
    z = len(static["zone_cap"])
    za, zs, zl = (np.zeros(z, dtype=np.int64) for _ in range(3))
    per_step = np.zeros((steps, N_COUNTERS), dtype=np.int64)
    pen = np.zeros(steps)
    bikes_hist = np.zeros((steps, len(bikes)), dtype=np.int32)
    ptr = 0
    for k in range(steps):
        c = np.zeros(N_COUNTERS, dtype=np.int64)
        ptr = process_slot(ptr, start_min + slot_minutes * (k + 1), ev["time"], ev["type"], ev["station"], ev["trip"],
                           bikes, static["cap"], alive, static["walk_nbrs"], static["all_sorted"], static["zone_of"],
                           c, za, zs, zl)
        per_step[k], pen[k], bikes_hist[k] = c, penalty(c, rw), bikes
    return {"counters": per_step, "penalty": pen, "zone_attempts": za, "zone_served": zs, "zone_lost": zl, "bikes": bikes_hist}
