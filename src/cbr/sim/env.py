"""Gymnasium environment: one truck rebalancing Manhattan bike stations over one day."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cbr.config import load_config
from cbr.data.splits import dates_in_split
from cbr.sim import core
from cbr.sim.data import build_events, calendar_flags, load_day, load_forecast, load_static
from cbr.sim.truck import apply_truck_action, compute_action_mask

class ValidActionDiscrete(spaces.Discrete):
    """Discrete space whose ``sample()`` only returns currently valid actions.

    ``env.step`` raises ValueError on invalid actions, so generic tools such as
    gymnasium's ``check_env`` that call ``action_space.sample()`` must sample from the mask.
    """

    def __init__(self, n: int, mask_fn):
        super().__init__(n)
        self._mask_fn = mask_fn

    def sample(self, mask=None):
        if mask is None:
            mask = self._mask_fn().astype(np.int8)
        return super().sample(mask)


SHIFT_SPLITS = ("shift_post",)  # splits whose files live under the shift/ folders


class RebalancingEnv(gym.Env):
    """Observation: 125 floats in [-1, 1]; action: Discrete(41) (0 no-op, 1..20 pickup zone, 21..40 dropoff zone).

    Args:
        split: rl_train, rl_val, rl_test, shift_pre or shift_post (days to sample from).
        forecast_source: name of a file under artifacts/forecasts (none, perfect, seasonal_naive, best, ...).
        random_start: if True the truck starts in a random zone, else in ``sim.eval_start_zone``.
    """
    metadata = {"render_modes": []}

    def __init__(self, split: str = "rl_train", forecast_source: str = "none", cfg: dict | None = None,
                 random_start: bool = True, reward_mode: str | None = None):
        super().__init__()
        self.cfg = cfg or load_config()
        self.split, self.source, self.random_start = split, forecast_source, random_start
        self.sim, self.rw = self.cfg["sim"], self.cfg["reward"]
        self.reward_mode = reward_mode or self.rw["mode"]
        self.slot_min = self.cfg["time"]["slot_minutes"]
        self.steps = self.cfg["time"]["episode_steps"]
        self.start_slot = self.cfg["time"]["episode_start_slot"]
        self.static = load_static(self.cfg)
        self.Z = len(self.static["zone_cap"])
        self.N = len(self.static["cap"])
        self.shift = split in SHIFT_SPLITS
        self.dates = [str(d) for d in dates_in_split(split, self.cfg)]
        self.fc_index, self.fc = load_forecast(self.cfg, forecast_source, self.shift and True)
        # shift_pre days are ordinary 2024 days, so they use the main forecast files
        if split == "shift_pre":
            self.fc_index, self.fc = load_forecast(self.cfg, forecast_source, False)
        slots_path = self.cfg["paths"]["processed"] / ("shift" if self.shift else "") / "slots.parquet"
        self.cal = calendar_flags(str(slots_path))
        self.observation_space = spaces.Box(-1.0, 1.0, (125,), np.float32)
        self.action_space = ValidActionDiscrete(1 + 2 * self.Z, lambda: self.action_masks())
        self._events_cache: dict[str, tuple] = {}
        self._ptr_zone = self.static["zone_ptr"][:-1]
        self._zone_n = np.diff(self.static["zone_ptr"]).astype(np.float64)
        self.k = 0

    # ------------------------------------------------------------------ helpers
    def _load_events(self, date: str):
        if date not in self._events_cache:
            if len(self._events_cache) >= 24:
                self._events_cache.pop(next(iter(self._events_cache)))
            day = load_day(self.cfg, date, self.shift)
            self._events_cache[date] = (build_events(day), len(day["start_idx"]))
        return self._events_cache[date]

    def _forecast_net(self, k: int) -> np.ndarray:
        """Forecast net inflow (dropoffs - pickups) for horizons 0..3 at step k: (4, Z)."""
        p = self.fc[self.fc_index[self.date], min(k, self.steps - 1)]
        return p[:, :, 1] - p[:, :, 0]

    def obs_for(self, truck_zone: int, truck_load: int) -> np.ndarray:
        """Build the 125-dim observation for a truck at ``truck_zone`` carrying ``truck_load`` bikes."""
        cap, zc = self.static["cap"], self.static["zone_cap"]
        o = np.zeros(125, dtype=np.float32)
        o[0:20] = np.add.reduceat(self.bikes, self._ptr_zone) / zc
        o[20:40] = np.add.reduceat((self.bikes == 0).astype(np.float64), self._ptr_zone) / self._zone_n
        o[40:60] = np.add.reduceat((self.bikes == cap).astype(np.float64), self._ptr_zone) / self._zone_n
        net = self._forecast_net(self.k)
        o[60:80] = np.clip((net[0] + net[1]) / zc, -1, 1)
        o[80:100] = np.clip((net[2] + net[3]) / zc, -1, 1)
        o[100 + truck_zone] = 1.0
        o[120] = truck_load / self.sim["truck_capacity"]
        sod = self.start_slot + min(self.k, self.steps - 1)
        o[121], o[122] = np.sin(2 * np.pi * sod / 48), np.cos(2 * np.pi * sod / 48)
        o[123] = 1.0 if self.cal[self.date] else 0.0
        o[124] = self.k / self.steps
        return o

    def mask_for(self, truck_zone: int, truck_load: int) -> np.ndarray:
        return compute_action_mask(self.bikes, truck_zone, truck_load, self.static, self.sim, self.slot_min)

    def action_masks(self) -> np.ndarray:
        """Valid-action mask for the (single) truck."""
        return self.mask_for(self.truck_zone, self.truck_load)

    def _obs(self) -> np.ndarray:
        return self.obs_for(self.truck_zone, self.truck_load)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed: int | None = None, options: dict | None = None):
        """Start a day. options: date, init_fill, start_zone."""
        super().reset(seed=seed)
        options = options or {}
        self.date = str(options.get("date") or self.dates[self.np_random.integers(len(self.dates))])
        self.ev, self.n_trips = self._load_events(self.date)
        cap = self.static["cap"]
        if options.get("init_fill") is not None:
            fill = np.full(self.N, float(options["init_fill"]))
        else:
            lo, hi = self.sim["init_fill_train_range"]
            f = self.np_random.uniform(lo, hi)
            fill = np.clip(f + self.np_random.normal(0, self.sim["init_fill_station_noise_sd"], self.N), 0.05, 0.95)
        self.bikes = np.rint(fill * cap).astype(np.int64)
        self.initial_total = int(self.bikes.sum())
        self.truck_load = 0
        sz = options.get("start_zone")
        if sz is None:
            sz = int(self.np_random.integers(self.Z)) if self.random_start else self.sim["eval_start_zone"]
        self.truck_zone = int(sz)
        self.noop = core.run_noop_day(self.bikes, self.ev, self.static, self.n_trips, self.rw, 360, self.steps, self.slot_min)
        self.alive = np.ones(self.n_trips, dtype=np.bool_)
        self.ptr, self.k = 0, 0
        self.cum = np.zeros(core.N_COUNTERS, dtype=np.int64)
        self.za, self.zs, self.zl = (np.zeros(self.Z, dtype=np.int64) for _ in range(3))
        self.km_total, self.moved_total, self.actions_taken = 0.0, 0, 0
        self.penalty_total, self.return_total = 0.0, 0.0
        self.empty_hours, self.full_hours = 0.0, 0.0
        self.history = {"bikes": [], "truck_zone": [], "action": [], "moved": [], "lost_cum": []}
        return self._obs(), {"date": self.date}

    def advance(self, km: float, moved: int):
        """Process slot k's trips after the truck(s) acted, compute the reward, k += 1."""
        c = np.zeros(core.N_COUNTERS, dtype=np.int64)
        self.ptr = core.process_slot(self.ptr, 360 + self.slot_min * (self.k + 1), self.ev["time"], self.ev["type"],
                                     self.ev["station"], self.ev["trip"], self.bikes, self.static["cap"], self.alive,
                                     self.static["walk_nbrs"], self.static["all_sorted"], self.static["zone_of"],
                                     c, self.za, self.zs, self.zl)
        self.cum += c
        self.empty_hours += 0.5 * float((self.bikes == 0).sum())
        self.full_hours += 0.5 * float((self.bikes == self.static["cap"]).sum())
        pen = core.penalty(c, self.rw)
        cost = self.rw["truck_km_cost"] * km + self.rw["bike_handling_cost"] * moved
        base = (self.noop["penalty"][self.k] - pen) if self.reward_mode == "relative_to_noop" else -pen
        r = self.rw["scale"] * (base - cost)
        self.penalty_total += pen
        self.return_total += r
        self.km_total += km
        self.moved_total += moved
        self.history["bikes"].append(self.bikes.copy())     # inventory after the slot, for the demo
        self.history["lost_cum"].append(int(self.cum[core.LOST]))
        self.k += 1
        terminated = self.k == self.steps
        return r, terminated

    def step(self, action: int):
        action = int(action)
        if not self.action_masks()[action]:
            raise ValueError(f"invalid action {action}")
        self.truck_zone, self.truck_load, km, moved = apply_truck_action(
            action, self.bikes, self.truck_zone, self.truck_load, self.static, self.sim)
        self.actions_taken += int(action != 0)
        r, terminated = self.advance(km, moved)
        self.history["truck_zone"].append(self.truck_zone)
        self.history["action"].append(action)
        self.history["moved"].append(moved)
        return self._obs(), float(r), terminated, False, {}

    # ------------------------------------------------------------------ metrics
    def check_invariants(self) -> None:
        """Assert the conservation and bounds invariants (used by tests)."""
        c = self.cum
        expected = self.initial_total - c[core.SERVED] + c[core.DOCKED] + c[core.SHORT_REDIRECT] + c[core.LONG_REDIRECT]
        assert self.bikes.sum() + self.truck_load == expected, "bike conservation violated"
        assert (self.bikes >= 0).all() and (self.bikes <= self.static["cap"]).all()
        assert self.za.sum() == c[core.SERVED] + c[core.LOST]

    def episode_metrics(self) -> dict:
        """Metrics of the (possibly unfinished) episode so far."""
        c, kk = self.cum, max(self.k, 1)
        noop_c = self.noop["counters"][:kk].sum(axis=0)
        attempts = int(c[core.SERVED] + c[core.LOST])
        return {
            "date": self.date, "pickup_attempts": attempts,
            "served_rate": float(c[core.SERVED] / max(attempts, 1)), "lost": int(c[core.LOST]), "walked": int(c[core.WALKED]),
            "short_redirects": int(c[core.SHORT_REDIRECT]), "long_redirects": int(c[core.LONG_REDIRECT]),
            "overflow": int(c[core.OVERFLOW]),
            "trips_saved_vs_noop": int(noop_c[core.LOST] - c[core.LOST]),
            "penalty_saved_vs_noop": float(self.noop["penalty"][:kk].sum() - self.penalty_total),
            "truck_km": float(self.km_total), "bikes_moved": int(self.moved_total), "actions_taken": int(self.actions_taken),
            "empty_station_hours": float(self.empty_hours), "full_station_hours": float(self.full_hours),
            "episode_return": float(self.return_total), "noop_lost": int(noop_c[core.LOST]),
            "zone_attempts": self.za.copy(), "zone_served": self.zs.copy(), "zone_lost": self.zl.copy(),
            "zone_lost_noop": self.noop["zone_lost"].copy(),
        }
