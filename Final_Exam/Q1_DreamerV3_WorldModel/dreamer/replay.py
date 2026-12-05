"""Replay buffer of fixed-length sequences, and the episode file format.

Steps are stored in one flat ring in the order they happened. A training sequence is any 64 consecutive steps
(uniform start); sequences may cross episode boundaries, and `is_first` tells the RSSM to reset there (as in the
official implementation's chunked replay).

Step convention (also the `.npz` episode format in training_data/, see training_data/README.md):
    obs_*        observation x_t at step t
    action       a_{t-1}: the command that led INTO step t (zeros when is_first)
    reward       r_t received on arriving at step t (0 when is_first)
    is_first     t is the first step of an episode
    is_last      t is the last stored step (terminal or time limit)
    is_terminal  the episode really ended at t (collision or arrival), so the value after it is 0
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

OBS_KEYS = ("lidar", "goal", "vel", "prev_action")
STEP_KEYS = ("action", "reward", "is_first", "is_last", "is_terminal")


def obs_vector(lidar, goal, vel, prev_action):
    """The 45-value model input: 36 LiDAR ranges (m), goal [rho (m), sin theta, cos theta], body velocity
    [vx, vy, wz], previous action (3). The goal angle is given as sin/cos so it has no jump at +-pi."""
    lidar, goal = np.asarray(lidar, np.float32), np.asarray(goal, np.float32)
    g = np.stack([goal[..., 0], np.sin(goal[..., 1]), np.cos(goal[..., 1])], -1)
    return np.concatenate([lidar, g, np.asarray(vel, np.float32), np.asarray(prev_action, np.float32)], -1)


def episode_obs_vector(ep):
    return obs_vector(ep["lidar"], ep["goal"], ep["vel"], ep["prev_action"]).astype(np.float32)


def save_episode(path, ep: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in ep.items()})
    return path


def load_episode(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class Replay:
    def __init__(self, capacity=1_000_000, seq_len=64, obs_dim=45, act_dim=3, seed=0):
        self.cap, self.T = int(capacity), int(seq_len)
        self.obs = np.zeros((self.cap, obs_dim), np.float32)
        self.act = np.zeros((self.cap, act_dim), np.float32)
        self.rew = np.zeros(self.cap, np.float32)
        self.first = np.zeros(self.cap, np.float32)
        self.term = np.zeros(self.cap, np.float32)
        self.n = 0                    # total steps ever added
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return min(self.n, self.cap)

    def add_step(self, obs_vec, action, reward, is_first, is_terminal):
        i = self.n % self.cap
        self.obs[i], self.act[i], self.rew[i] = obs_vec, action, reward
        self.first[i], self.term[i] = float(is_first), float(is_terminal)
        self.n += 1

    def add_episode(self, ep: dict):
        obs = episode_obs_vector(ep)
        for t in range(len(obs)):
            self.add_step(obs[t], ep["action"][t], ep["reward"][t], ep["is_first"][t], ep["is_terminal"][t])

    def sample(self, batch, device="cpu"):
        """(B, T) batch of consecutive steps (uniform starts; the newest partial window is excluded)."""
        size = len(self)
        assert size > self.T, "not enough data"
        if self.n <= self.cap:
            starts = self.rng.integers(0, size - self.T, batch)
        else:          # ring has wrapped: avoid windows that cross the write head
            head = self.n % self.cap
            starts = (head + self.rng.integers(0, self.cap - self.T, batch)) % self.cap
        idx = (starts[:, None] + np.arange(self.T)[None]) % self.cap
        first = self.first[idx].copy()
        first[:, 0] = 1.0            # each window starts from the initial state
        t = lambda x: torch.as_tensor(x, device=device)
        return {"obs": t(self.obs[idx]), "action": t(self.act[idx]), "reward": t(self.rew[idx]),
                "is_first": t(first), "is_terminal": t(self.term[idx])}
