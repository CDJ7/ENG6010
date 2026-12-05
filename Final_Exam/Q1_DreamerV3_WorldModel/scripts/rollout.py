"""Run policies in the 2-D twin: one episode with recording, and the fixed 2-D evaluation set used during training."""
from __future__ import annotations

import numpy as np

from scripts.common import EpisodeRecorder
from envs.go2_nav_2d import Go2Nav2D, NavConfig
from dreamer.replay import obs_vector

EVAL2D_SEED = 10_000          # 2-D evaluation episodes use world seeds 10000.. (training never resets with these)


def run_episode(env, act_fn, reset_kw=None, record=True, meta=None):
    """act_fn(obs, is_first) -> action in [-1, 1]^3. Returns (episode dict or None, summary dict)."""
    obs, info = env.reset(**(reset_kw or {}))
    rec = EpisodeRecorder(env.world, meta) if record else None
    a_prev = np.zeros(3, np.float32)
    first, ret, done = True, 0.0, False
    r = 0.0
    while True:
        if rec is not None:
            rec.add(obs, a_prev, 0.0 if first else r, first, False, False, (*env.xy, env.yaw))
        a = np.asarray(act_fn(obs, first), np.float32)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        first, a_prev = False, a
        if term or trunc:
            if rec is not None:
                rec.add(obs, a, r, False, True, term, (*env.xy, env.yaw))
            break
    succ = bool(info["arrived"])
    summ = {"return": ret, "success": succ, "collision": bool(info["collided"]), "steps": info["t"],
            "time_s": info["t"] * env.cfg.dt, "path_m": info["path_m"], "shortest_m": info["shortest"],
            "spl": (max(info["shortest"] - env.cfg.arrive_m, 0.05) /
                    max(info["path_m"], info["shortest"] - env.cfg.arrive_m, 0.05)) if succ else 0.0,
            "world": info["world"]}
    return (rec.finish() if rec is not None else None), summ


class AgentPolicy:
    """Wraps Agent.policy into act_fn(obs, is_first) for a single environment."""

    def __init__(self, agent, explore=False):
        self.agent, self.explore = agent, explore
        self.state, self.prev = None, np.zeros((1, 3), np.float32)

    def __call__(self, obs, first):
        if first:
            self.state, self.prev = None, np.zeros((1, 3), np.float32)
        x = obs_vector(**obs)[None]
        a, self.state = self.agent.policy(self.state, self.prev, x, np.array([float(first)]), self.explore)
        self.prev = a.astype(np.float32)
        return a[0]


def eval_2d(agent, n=30, seed=EVAL2D_SEED, cfg=None):
    env = Go2Nav2D(cfg or NavConfig())
    pol = AgentPolicy(agent, explore=False)
    rows = [run_episode(env, pol, {"seed": seed + i}, record=False)[1] for i in range(n)]
    keys = ("return", "success", "collision", "steps", "spl")
    return {f"eval2d/{k}": float(np.mean([r[k] for r in rows])) for k in keys}
