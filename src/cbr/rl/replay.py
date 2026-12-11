"""Fixed-size experience replay buffer (uniform sampling) stored in numpy arrays."""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Stores (obs, action, reward, next_obs, terminated, next_mask) transitions in a ring buffer."""

    def __init__(self, capacity: int, obs_dim: int, n_actions: int, seed: int = 0):
        self.cap, self.size, self.pos = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros(capacity, np.int32)
        self.reward = np.zeros(capacity, np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.next_mask = np.ones((capacity, n_actions), bool)
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated, next_mask) -> None:
        i = self.pos
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.terminated[i], self.next_mask[i] = next_obs, float(terminated), next_mask
        self.pos = (self.pos + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        idx = self.rng.integers(0, self.size, batch_size)
        return {"obs": self.obs[idx], "action": self.action[idx], "reward": self.reward[idx],
                "next_obs": self.next_obs[idx], "terminated": self.terminated[idx], "next_mask": self.next_mask[idx]}

    def __len__(self) -> int:
        return self.size
