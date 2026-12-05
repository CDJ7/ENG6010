"""Fast 2-D Go2 twin for goal reaching with obstacle avoidance (Q1 training environment).

Built from Phase 2's goal_env.py (Unitree-Dog-Claude-Dog-/Phase_2_Investigator/navigation/rl/goal_env.py:
rotated-footprint collision test, LiDAR ray marching, first-order velocity lag, randomisation), changed for Q1:
10 Hz decisions, 36 rays, the slide's action mapping, a reward with deliberately different scales, procedural
rooms / corridors / cylinders (world.py), and the observation dict the exam slides describe.

Observation x_t (dict, 10 Hz):
    lidar        (36,) float32  ranges (m) in [0, d_max = 3.0], ray k at body angle k * 10 deg (0 = ahead, CCW)
    goal         (2,)  float32  [rho (m), theta (rad, body frame, CCW +)]
    vel          (3,)  float32  measured body velocity [vx (m/s), vy (m/s), wz (rad/s)]
    prev_action  (3,)  float32  a_{t-1} in [-1, 1]
Action a_t in [-1, 1]^3 -> command (see `action_to_cmd`):
    vx = (a0 + 1) / 2 * VX_MAX  (forward only, never backs blindly; the slide's (a0 + 1) x 0.4 rescaled to the
                                 project limit 0.3 m/s)
    vy = a1 * VY_MAX            (0.15 m/s, navigation/velocity.py NAV_LIMITS)
    wz = a2 * WZ_MAX            (0.5 rad/s, the lab-run turn rate)
Reward (deliberately different scales, for Q1.2):
    + 1.0 x geodesic progress (m)  ~ +0.03 per step at full speed
    - 10  on collision (episode ends)
    - 0.005 per step (time cost)
    + 10  on arrival within 0.35 m of the goal (episode ends)
Time limit 400 steps (40 s), truncation (not terminal).
Domain randomisation every reset: world (room / corridor / house, random boxes, cylinders, goal waypoints),
velocity lag tau 0.08-0.30 s, speed gain 0.85-1.10, command noise, LiDAR noise 0-3 cm and 0-5 % dropped rays,
velocity measurement noise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .world import BODY, random_world, sample_start_goal

N_RAYS = 36
D_MAX = 3.0
VX_MAX, VY_MAX, WZ_MAX = 0.30, 0.15, 0.50


def action_to_cmd(a, vy_enabled=True):
    """[-1, 1]^3 -> (vx, vy, wz) in m/s, m/s, rad/s (clamped to the project limits)."""
    a = np.clip(np.asarray(a, float), -1, 1)
    vx = (a[..., 0] + 1) / 2 * VX_MAX
    vy = a[..., 1] * VY_MAX if vy_enabled else np.zeros_like(a[..., 1])
    wz = a[..., 2] * WZ_MAX
    return np.stack([vx, vy, wz], -1)


def cmd_to_action(cmd):
    """Inverse of action_to_cmd (for teleop logs: measured velocities -> actions), clipped to [-1, 1]."""
    cmd = np.asarray(cmd, float)
    a0 = cmd[..., 0] / VX_MAX * 2 - 1
    return np.clip(np.stack([a0, cmd[..., 1] / VY_MAX, cmd[..., 2] / WZ_MAX], -1), -1, 1)


@dataclass
class NavConfig:
    dt: float = 0.1
    substeps: int = 2
    n_rays: int = N_RAYS
    d_max: float = D_MAX
    vy_enabled: bool = True
    lag: tuple = (0.08, 0.30)
    gain: tuple = (0.85, 1.10)
    cmd_noise: float = 0.03
    lidar_noise: tuple = (0.0, 0.03)
    ray_dropout: tuple = (0.0, 0.05)
    vel_noise: float = 0.02
    goal_dist: tuple = (1.5, 6.0)
    arrive_m: float = 0.35
    max_steps: int = 400
    w_progress: float = 1.0
    r_collision: float = -10.0
    r_time: float = -0.005
    r_arrive: float = 10.0
    world_mix: tuple = (0.45, 0.25, 0.30)
    randomize: bool = True

    def to_dict(self):
        return asdict(self)


class Go2Nav2D:
    """Gym-like API: reset(seed) -> obs, info; step(a) -> obs, reward, terminated, truncated, info."""

    def __init__(self, cfg: NavConfig | None = None, seed=None):
        self.cfg = cfg or NavConfig()
        self.rng = np.random.default_rng(seed)
        L, Wd = BODY
        e = np.linspace(-L / 2, L / 2, 15)
        s = np.linspace(-Wd / 2, Wd / 2, 7)
        self.body_pts = np.unique(np.vstack([np.column_stack((e, np.full_like(e, -Wd / 2))),
                                             np.column_stack((e, np.full_like(e, Wd / 2))),
                                             np.column_stack((np.full_like(s, -L / 2), s)),
                                             np.column_stack((np.full_like(s, L / 2), s))]), axis=0)
        self.ray_angles = np.arange(self.cfg.n_rays) * 2 * np.pi / self.cfg.n_rays
        self.ray_steps = np.arange(0.025, self.cfg.d_max + 1e-9, 0.025)
        self.world = None

    # ---------------------------------------------------------------- geometry
    def fits(self, xy, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        p = np.asarray(xy)[None] + self.body_pts @ np.array([[c, s], [-s, c]])
        r, cc = self.world.cells(p)
        H, W = self.world.shape
        if (r < 0).any() or (r >= H).any() or (cc < 0).any() or (cc >= W).any():
            return False
        return not self.world.blocked[r, cc].any()

    def true_lidar(self, xy=None, yaw=None):
        xy = self.xy if xy is None else xy
        yaw = self.yaw if yaw is None else yaw
        ang = yaw + self.ray_angles
        p = np.asarray(xy)[None, None] + self.ray_steps[None, :, None] * np.stack([np.cos(ang), np.sin(ang)], -1)[:, None]
        r, c = self.world.cells(p)
        H, W = self.world.shape
        out = (r < 0) | (r >= H) | (c < 0) | (c >= W)
        hit = out | self.world.blocked[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)]
        return np.where(hit.any(1), self.ray_steps[hit.argmax(1)], self.cfg.d_max)

    def goal_body(self):
        rel = self.goal - self.xy
        rho = float(np.hypot(*rel))
        th = float((np.arctan2(rel[1], rel[0]) - self.yaw + np.pi) % (2 * np.pi) - np.pi)
        return np.array([rho, th], np.float32)

    def geo(self, xy):
        r, c = self.world.cells(xy)
        H, W = self.world.shape
        if not (0 <= r < H and 0 <= c < W):
            return np.inf
        return float(self.field[r, c])

    # ---------------------------------------------------------------- episode
    def reset(self, seed=None, world=None, start=None):
        """world/start let evaluation fix the scene: start = (xy, yaw, goal_xy)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        rng, cfg = self.rng, self.cfg
        while True:
            self.world = world if world is not None else random_world(rng, cfg.world_mix)
            if start is not None:
                xy, yaw, goal = start
                self.field = self.world.geodesic(goal)
                r, c = self.world.cells(xy)
                sg = (np.asarray(xy, float), float(yaw), np.asarray(goal, float), self.field, float(self.field[r, c]))
            else:
                sg = sample_start_goal(self.world, rng, cfg.goal_dist)
            if sg is not None and self.fits(sg[0], sg[1]):
                break
            if start is not None or world is not None:
                raise ValueError("start pose does not fit in the given world")
        self.xy, self.yaw, self.goal, self.field, self.shortest = sg
        R = cfg.randomize
        self.tau = rng.uniform(*cfg.lag) if R else np.mean(cfg.lag)
        self.gain = rng.uniform(*cfg.gain) if R else 1.0
        self.lnoise = rng.uniform(*cfg.lidar_noise) if R else 0.0
        self.drop = rng.uniform(*cfg.ray_dropout) if R else 0.0
        self.v = np.zeros(3)
        self.prev_a = np.zeros(3, np.float32)
        self.t = 0
        self.d = self.geo(self.xy)
        self.path_m = 0.0
        self.traj = [(*self.xy, self.yaw)]
        return self._obs(), self._info()

    def _obs(self):
        rng, cfg = self.rng, self.cfg
        lid = self.true_lidar()
        if cfg.randomize:
            lid = lid + rng.normal(0, self.lnoise, lid.shape)
            lid = np.where(rng.random(lid.shape) < self.drop, cfg.d_max, lid)
        vel = self.v + (rng.normal(0, cfg.vel_noise, 3) if cfg.randomize else 0)
        return {"lidar": np.clip(lid, 0, cfg.d_max).astype(np.float32), "goal": self.goal_body(),
                "vel": vel.astype(np.float32), "prev_action": self.prev_a.copy()}

    def _info(self):
        return {"world": self.world.kind, "base": self.world.base, "geodesic": self.d, "shortest": self.shortest,
                "path_m": self.path_m, "t": self.t}

    def step(self, action):
        cfg = self.cfg
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        cmd = action_to_cmd(a, cfg.vy_enabled) * self.gain
        if cfg.randomize:
            cmd = cmd + self.rng.normal(0, cfg.cmd_noise, 3) * np.array([VX_MAX, VY_MAX, WZ_MAX])
        h = cfg.dt / cfg.substeps
        alpha = 1 - np.exp(-h / self.tau)
        collided = False
        for _ in range(cfg.substeps):
            self.v += (cmd - self.v) * alpha
            c, s = np.cos(self.yaw), np.sin(self.yaw)
            nxt = self.xy + h * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1]])
            nyaw = (self.yaw + h * self.v[2] + np.pi) % (2 * np.pi) - np.pi
            if not self.fits(nxt, nyaw):
                collided = True
                self.v[:] = 0
                break
            self.path_m += float(np.hypot(*(nxt - self.xy)))
            self.xy, self.yaw = nxt, nyaw
        self.t += 1
        self.traj.append((*self.xy, self.yaw))
        d = self.geo(self.xy)
        progress = float(np.clip(self.d - d, -0.5, 0.5)) if np.isfinite(d) and np.isfinite(self.d) else 0.0
        self.d = d
        arrived = bool(np.hypot(*(self.goal - self.xy)) <= cfg.arrive_m) and not collided
        r = cfg.w_progress * progress + cfg.r_time
        if collided:
            r += cfg.r_collision
        if arrived:
            r += cfg.r_arrive
        self.prev_a = a
        info = self._info()
        info.update(arrived=arrived, collided=collided, progress=progress)
        term = arrived or collided
        trunc = (not term) and self.t >= cfg.max_steps
        return self._obs(), float(r), term, trunc, info
