"""Goal reaching on the full MuJoCo Go2 (evaluation and videos), through the real dog's code path.

The scene is a simulator environment from the reference repo (Phase_2_Investigator: SimSession) plus random
box / cylinder obstacles added as MuJoCo geoms, and a goal marker the LiDAR cannot see (geom group 2). The robot
is driven through `real_robot.session.RealGo2Session(SimLink(sim))`: odometry-frame point clouds, the same
cloud -> scan conversion as the real dog (`cloud_to_scan`), velocity commands with the dead-man, and the
terminal stop key. Only collision detection uses the simulator directly (MuJoCo contacts).

Observation building (`Go2Observer`) is shared with real/deploy.py:
  lidar        the session's obstacle points in the scan band (0.12-0.60 m above the floor), binned into 36
               sectors of 10 deg (sector k centred on k * 10 deg, CCW, 0 = ahead); the nearest return per sector,
               d_max (3 m) when the sector has no return. Points closer than 0.20 m are the dog itself.
  goal         [rho, theta] from the odometry pose and the goal point
  vel          body-frame velocity from finite differences of the odometry pose (the same on the real dog)
  prev_action  a_{t-1}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

Q1 = Path(__file__).resolve().parents[1]
FINAL = Q1.parent
if str(FINAL) not in sys.path:
    sys.path.insert(0, str(FINAL))
from common.paths import setup  # noqa: E402

setup()

from .go2_nav_2d import D_MAX, N_RAYS, action_to_cmd  # noqa: E402
from .world import BODY, RES, World, sample_start_goal  # noqa: E402

HELDOUT_ENVS = ("csi_office", "csi_apartment", "csi_warehouse")      # never used by the 2-D twin
SCAN_BAND = (0.12, 0.60)


# ------------------------------------------------------------------------------------------- observations
def points_to_sectors(p_body, n=N_RAYS, d_max=D_MAX, r_min=0.20):
    """Body-frame xy points -> n sector ranges (nearest per sector, d_max where empty)."""
    p = np.asarray(p_body, float)
    out = np.full(n, d_max, np.float32)
    if len(p) == 0:
        return out
    r = np.hypot(p[:, 0], p[:, 1])
    a = np.arctan2(p[:, 1], p[:, 0])
    ok = (r >= r_min) & (r < d_max)
    k = np.round(a[ok] / (2 * np.pi / n)).astype(int) % n
    np.minimum.at(out, k, r[ok].astype(np.float32))
    return out


class Go2Observer:
    """Builds the Q1 observation dict from a session (SimSession, RealGo2Session over SimLink or Go2Link)."""

    def __init__(self, session, goal_xy, band=SCAN_BAND):
        self.s, self.goal = session, np.asarray(goal_xy, float)
        self.band = band
        self.prev_pose = None
        self.vel = np.zeros(3)

    def pose(self):
        st = self.s.state()
        return np.array([st.position[0], st.position[1], st.yaw]), st

    def lidar(self):
        scan = self.s.lidar()
        pw = scan.points_world()
        if len(pw):
            pw = pw[(pw[:, 2] >= self.band[0]) & (pw[:, 2] <= self.band[1])]
        x, y, yaw = self.pose()[0]
        c, s = np.cos(yaw), np.sin(yaw)
        d = pw[:, :2] - [x, y] if len(pw) else np.zeros((0, 2))
        pb = np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]) if len(d) else d
        return points_to_sectors(pb), scan

    def observe(self, prev_action, dt=0.1):
        pose, st = self.pose()
        if self.prev_pose is not None:
            dw = pose[:2] - self.prev_pose[:2]
            c, s = np.cos(pose[2]), np.sin(pose[2])
            dyaw = (pose[2] - self.prev_pose[2] + np.pi) % (2 * np.pi) - np.pi
            v = np.array([c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1], dyaw]) / dt
            self.vel = 0.5 * self.vel + 0.5 * v                    # light smoothing of the finite difference
        self.prev_pose = pose
        lid, scan = self.lidar()
        rel = self.goal - pose[:2]
        th = (np.arctan2(rel[1], rel[0]) - pose[2] + np.pi) % (2 * np.pi) - np.pi
        obs = {"lidar": lid, "goal": np.array([np.hypot(*rel), th], np.float32),
               "vel": self.vel.astype(np.float32), "prev_action": np.asarray(prev_action, np.float32)}
        return obs, pose, scan


# ------------------------------------------------------------------------------------------- scene
def prims_xml(prims, goal=None, height=0.5):
    parts = []
    for i, p in enumerate(prims):
        if p[0] == "box":
            _, cx, cy, sx, sy, yaw = p
            q = f"{np.cos(yaw / 2):.6g} 0 0 {np.sin(yaw / 2):.6g}"
            parts.append(f'<geom name="q1_box{i}" type="box" pos="{cx:.4g} {cy:.4g} {height / 2:.4g}" '
                         f'size="{sx / 2:.4g} {sy / 2:.4g} {height / 2:.4g}" quat="{q}" rgba="0.55 0.45 0.35 1" group="0"/>')
        else:
            _, cx, cy, r = p
            parts.append(f'<geom name="q1_cyl{i}" type="cylinder" pos="{cx:.4g} {cy:.4g} {height / 2 + 0.05:.4g}" '
                         f'size="{r:.4g} {height / 2 + 0.05:.4g}" rgba="0.35 0.45 0.60 1" group="0"/>')
    if goal is not None:
        parts.append(f'<geom name="q1_goal" type="cylinder" pos="{goal[0]:.4g} {goal[1]:.4g} 0.004" size="0.35 0.004" '
                     f'rgba="0.1 0.85 0.2 0.55" group="2" contype="0" conaffinity="0"/>')
        parts.append(f'<geom name="q1_goal_pole" type="cylinder" pos="{goal[0]:.4g} {goal[1]:.4g} 0.6" size="0.02 0.6" '
                     f'rgba="0.1 0.85 0.2 0.9" group="2" contype="0" conaffinity="0"/>')
    return "".join(parts)


def scene_patch(prims, goal=None):
    from sim_env.scene_xml import append_xml, patch_file

    def patch(path):
        patch_file(path, lambda root: append_xml(root, "worldbody", prims_xml(prims, goal)))
    return patch


def rasterize_model(model, data, exclude_geoms=(), band=(0.05, 0.60), res=RES, pad=0.5):
    """Occupancy grid of a compiled MuJoCo model: every colliding box / cylinder / capsule / sphere that
    overlaps the height band. Returns (blocked, origin)."""
    import mujoco
    G = mujoco.mjtGeom
    items = []
    for g in range(model.ngeom):
        if g in exclude_geoms or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
            continue
        t = model.geom_type[g]
        if t not in (G.mjGEOM_BOX, G.mjGEOM_CYLINDER, G.mjGEOM_CAPSULE, G.mjGEOM_SPHERE):
            continue
        R = data.geom_xmat[g].reshape(3, 3)
        c, h = data.geom_xpos[g], model.geom_size[g]
        if t == G.mjGEOM_BOX:
            zext = np.abs(R[2]) @ h
        elif t == G.mjGEOM_SPHERE:
            zext = h[0]
        else:
            zext = abs(R[2, 2]) * h[1] + h[0]
        if c[2] + zext < band[0] or c[2] - zext > band[1]:
            continue
        items.append((t, c.copy(), h.copy(), R.copy()))
    ext = []
    for t, c, h, R in items:
        r = (np.abs(R[:2]) @ h) if t == G.mjGEOM_BOX else np.full(2, max(h[0], h[1]))
        ext.append(np.r_[c[:2] - r, c[:2] + r])
    ext = np.array(ext)
    lo, hi = ext[:, :2].min(0) - pad, ext[:, 2:].max(0) + pad
    W, H = int(np.ceil((hi[0] - lo[0]) / res)), int(np.ceil((hi[1] - lo[1]) / res))
    xs = lo[0] + (np.arange(W) + 0.5) * res
    ys = lo[1] + (np.arange(H) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    blocked = np.zeros((H, W), bool)
    for t, c, h, R in items:
        if t == G.mjGEOM_BOX:
            if abs(R[2, 2]) < 0.9:
                e = np.abs(R[:2]) @ h
                blocked |= (np.abs(X - c[0]) <= e[0]) & (np.abs(Y - c[1]) <= e[1])
            else:
                P = np.stack([X - c[0], Y - c[1], np.zeros_like(X)], -1) @ R
                blocked |= (np.abs(P[..., 0]) <= h[0]) & (np.abs(P[..., 1]) <= h[1])
        else:
            rad = h[0] if t != G.mjGEOM_CAPSULE or abs(R[2, 2]) > 0.9 else h[0] + h[1]
            blocked |= (X - c[0]) ** 2 + (Y - c[1]) ** 2 <= rad ** 2
    blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = True     # the map's edge is a wall
    return blocked, lo


class MujocoNavScene:
    """One evaluation episode's scene: environment + obstacles + goal, opened as a session over SimLink."""

    def __init__(self, env_id, prims, start_xy, start_yaw, goal_xy, link=True):
        from real_robot.session import RealGo2Session, SimLink
        from sim_env.runtime import SimSession
        self.env_id, self.prims, self.goal = env_id, prims, np.asarray(goal_xy, float)
        self.sim = SimSession(env_id, scene_patch=scene_patch(prims, goal_xy),
                              spawn=(float(start_xy[0]), float(start_xy[1]), float(start_yaw)))
        self.sim.settle(1.5)
        self.session = RealGo2Session(SimLink(self.sim), keys=False) if link else self.sim

    def close(self):
        self.session.close() if hasattr(self.session, "link") else self.sim.close()


def episode_world(env_id, seed, n_prims=(2, 6), dist=(2.0, 6.0), min_clear=0.75):
    """Held-out evaluation episode: (World, start_xy, yaw, goal_xy, shortest m). Deterministic in (env_id, seed).
    Start and goal are in open space (>= 0.75 m from any obstacle), so every policy can stop within 0.35 m
    without the safety layer holding it back. The base map is rasterised from the empty MuJoCo scene (cached in training_data/floor_maps/)."""
    from .world import MAP_DIR, draw_prims, random_prims
    blocked0, origin = load_or_build_map(env_id)
    rng = np.random.default_rng(seed)
    free = np.argwhere(~blocked0)
    free_xy = origin + (free[:, ::-1] + 0.5) * RES
    for _ in range(50):
        prims = random_prims(rng, int(rng.integers(*n_prims)), free_xy, box=(0.25, 0.8), cyl=(0.12, 0.35))
        w = World(draw_prims(blocked0.copy(), origin, prims), origin, "heldout", env_id, prims)
        sg = sample_start_goal(w, rng, dist, min_clear=min_clear)
        if sg is not None:
            return w, sg[0], sg[1], sg[2], sg[4]
    raise RuntimeError(f"no episode for {env_id} seed {seed}")


def load_or_build_map(env_id):
    from .world import MAP_DIR
    f = MAP_DIR / f"{env_id}.npz"
    if f.exists():
        z = np.load(f)
        return ~z["free"], np.asarray(z["origin"], float)
    from sim_env.runtime import SimSession
    sim = SimSession(env_id)
    try:
        import mujoco
        mujoco.mj_forward(sim.model, sim.data)
        blocked, origin = rasterize_model(sim.model, sim.data, exclude_geoms=sim.robot_geoms)
    finally:
        sim.close()
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, free=~blocked, origin=origin, res=RES, env=env_id)
    return blocked, origin


def collided(sim, ignore=("q1_goal",)):
    return [c for c in sim.contacts() if not any(i in c.other_geom for i in ignore)]


def run_mujoco_episode(scene: MujocoNavScene, act_fn, max_steps=600, safety=None, frame_cb=None, arrive_m=0.35,
                       log=None):
    """Drive one episode at 10 Hz. act_fn(obs, first) -> a in [-1, 1]^3 (None for planner baselines that drive
    the session themselves). safety: a navigation.local.SafetyLayer applied as the last word, or None.
    Returns a summary dict and the trajectory."""
    sess, sim = scene.session, scene.sim
    ob = Go2Observer(sess, scene.goal)
    prev = np.zeros(3, np.float32)
    traj, interventions, path = [], 0, 0.0
    obs, pose, scan = ob.observe(prev)
    start = pose.copy()
    res = {"success": False, "collision": False, "timeout": False}
    for t in range(max_steps):
        a = np.asarray(act_fn(obs, t == 0), np.float32)
        cmd = action_to_cmd(a)
        sent = cmd.copy()
        if safety is not None:
            safety.observe(scan)
            st = sess.state()
            sent = np.array(safety.filter(st, *cmd), float)
            if np.abs(sent - cmd).max() > 1e-6:
                interventions += 1
        sess.cmd_vel(*sent)
        sess.step(0.1)
        if log is not None:
            log.append({"t": round(t * 0.1, 2), "a": a.round(4).tolist(), "cmd": cmd.round(4).tolist(),
                        "sent": sent.round(4).tolist(), "pose": pose.round(4).tolist()})
        prev = a
        obs, npose, scan = ob.observe(prev)
        path += float(np.hypot(*(npose[:2] - pose[:2])))
        pose = npose
        traj.append(pose.copy())
        if frame_cb is not None:
            frame_cb(t, obs, pose, cmd, sent)
        if collided(sim):
            res["collision"] = True
            break
        if np.hypot(*(scene.goal - pose[:2])) <= arrive_m:
            res["success"] = True
            break
    else:
        res["timeout"] = True
    sess.stop()
    res.update(steps=t + 1, time_s=round((t + 1) * 0.1, 2), path_m=round(path, 3), interventions=interventions,
               final_dist=round(float(np.hypot(*(scene.goal - pose[:2]))), 3), start=start.round(3).tolist())
    return res, np.array(traj)
