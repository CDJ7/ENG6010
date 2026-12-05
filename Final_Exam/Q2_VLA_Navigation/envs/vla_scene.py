"""Q2 scenes on the MuJoCo Go2: a building + named objects, the privileged expert, and episode recording.

The robot is driven through the real dog's code path, RealGo2Session(SimLink(sim)), as in Q1. The expert is
Phase 2's navigation stack (navigation.explorer.Navigator: LiDAR occupancy grid, cost-field planner, pure
pursuit, safety layer) given the target's true position: it drives to a stop point in front of the target
object, then turns to face it. Every 0.1 s tick records the front camera image, the state and the command.

Success (expert and VLA alike, `outcome_from_pose`): the robot stops with its centre within 0.75 m of the target
object's edge (about a 0.4 m nose gap) and FACING it: of the objects whose centre lies within +-35 deg of the
heading, the target is the closest. "Wrong object" = it stopped facing a different object within 0.75 m.
A stricter secondary metric, `success_nearest`, also requires the target to be the nearest object in any direction
(with objects only 1.2 m apart a neighbour can be as close at your side as the target in front, so this one is
geometrically ambiguous; it was the first definition and is kept for reference).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Q2 = Path(__file__).resolve().parents[1]
FINAL = Q2.parent
if str(FINAL) not in sys.path:
    sys.path.insert(0, str(FINAL))
from common.paths import import_q1_envs, setup  # noqa: E402

setup()
import_q1_envs()
from q1envs.go2_nav_mujoco import load_or_build_map  # noqa: E402   (Q1: 5 cm maps of the MuJoCo scenes)
from q1envs.world import RES, World, draw_prims  # noqa: E402

from .objects import RADIUS, Obj, instruction, lighting_xml, object_xml, sample_objects  # noqa: E402

FACING_DEG = 35.0          # an object is "in front" when its centre is within this bearing of the heading
STOP_EDGE = 0.55          # expert stop: robot centre this far from the object's edge (0.2 m nose gap)
SUCCESS_EDGE = 0.75
FINAL_EDGE = 0.60          # expert's final approach: creep forward until this close (or the safety layer stops it)


@dataclass
class EpisodeSpec:
    scene: str
    seed: int
    objects: list
    target: int
    start: tuple
    instruction: str
    split: str
    behind: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return {"scene": self.scene, "seed": self.seed, "objects": [o.to_dict() for o in self.objects],
                "target": self.target, "start": list(self.start), "instruction": self.instruction,
                "split": self.split, "behind": self.behind, **self.extra}


def edge_dist(xy, o: Obj):
    return float(np.hypot(xy[0] - o.x, xy[1] - o.y) - RADIUS[o.kind] * o.size)


def sample_episode(scene, seed, split="train", phrasing="train"):
    """Deterministic episode spec for (scene, seed)."""
    rng = np.random.default_rng(seed)
    blocked0, origin = load_or_build_map(scene)
    w0 = World(blocked0, origin)
    clear = w0.clearance()
    free = np.argwhere(clear >= 0.65)
    free_xy = origin + (free[:, ::-1] + 0.5) * RES
    for _ in range(100):
        objs = sample_objects(rng, free_xy)
        prims = [("cyl", o.x, o.y, RADIUS[o.kind] * o.size) for o in objs]
        w = World(draw_prims(blocked0.copy(), origin, prims), origin)
        c = w.clearance()
        cand = np.argwhere(c >= 0.55)
        if len(cand) < 50:
            continue
        t = objs[0]
        gxy = (t.x + RADIUS[t.kind] + 0.6, t.y)
        r, c = w.cells(gxy)
        if not (0 <= r < w.blocked.shape[0] and 0 <= c < w.blocked.shape[1]):
            continue                                           # approach point off the map: draw another layout
        fld = w.geodesic(gxy)
        # start 2-7 m (geodesic to near the target), anywhere with room to turn
        g = World(w.blocked, origin)
        best = None
        for _k in range(40):
            s = cand[rng.integers(len(cand))]
            sxy = origin + (s[::-1] + 0.5) * RES
            d = float(fld[s[0], s[1]])
            if 2.0 <= d <= 7.0 and all(edge_dist(sxy, o) > 0.6 for o in objs):
                best = sxy
                break
        if best is None:
            continue
        yaw = float(rng.uniform(-np.pi, np.pi))
        bearing = np.arctan2(t.y - best[1], t.x - best[0]) - yaw
        behind = bool(np.cos(bearing) < -0.3)
        order = rng.permutation(len(objs))                     # target not always first in the XML
        objs = [objs[i] for i in order]
        tgt = int(np.flatnonzero(order == 0)[0])
        ins = instruction(objs[tgt], rng, "test" if phrasing == "test" else "train", behind)
        return EpisodeSpec(scene, seed, objs, tgt, (float(best[0]), float(best[1]), yaw), ins, split, behind)
    raise RuntimeError(f"no episode for {scene} seed {seed}")


def outcome_from_pose(objects, target, pose):
    """Success metrics from the final pose [x, y, yaw] (see the module docstring)."""
    xy, yaw = np.asarray(pose[:2], float), float(pose[2])
    d = np.array([edge_dist(xy, o) for o in objects])
    b = np.array([abs((np.arctan2(o.y - xy[1], o.x - xy[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) for o in objects])
    front = np.flatnonzero(np.degrees(b) <= FACING_DEG)
    facing = int(front[np.argmin(d[front])]) if len(front) else -1
    near = int(np.argmin(d))
    ok = facing == target and d[target] <= SUCCESS_EDGE
    wrong = (not ok) and facing >= 0 and facing != target and d[facing] <= SUCCESS_EDGE
    return {"success": bool(ok), "wrong_object": bool(wrong),
            "success_nearest": bool(d[target] <= SUCCESS_EDGE and near == target),
            "target_edge_m": round(float(d[target]), 3), "target_bearing_deg": round(float(np.degrees(b[target])), 1),
            "facing_object": objects[facing].name if facing >= 0 else None,
            "nearest_object": objects[near].name, "nearest_edge_m": round(float(d[near]), 3)}


class VlaScene:
    """Opens the MuJoCo scene of an EpisodeSpec as a session over SimLink."""

    def __init__(self, spec: EpisodeSpec, randomize=True):
        from real_robot.session import RealGo2Session, SimLink
        from sim_env.runtime import SimSession
        from sim_env.scene_xml import append_xml, patch_file
        self.spec = spec
        rng = np.random.default_rng(spec.seed + 7)
        xml = "".join(object_xml(o, i, 0.12 if randomize else 0.0, rng) for i, o in enumerate(spec.objects))
        light = lighting_xml(rng) if randomize else ""

        def patch(path):
            patch_file(path, lambda root: append_xml(root, "worldbody", xml + light))
        self.sim = SimSession(spec.scene, scene_patch=patch, spawn=spec.start)
        self.sim.settle(1.5)
        self.session = RealGo2Session(SimLink(self.sim), keys=False)

    @property
    def target(self) -> Obj:
        return self.spec.objects[self.spec.target]

    def outcome(self):
        st = self.session.state()
        return outcome_from_pose(self.spec.objects, self.spec.target, (st.position[0], st.position[1], st.yaw))

    def collided(self):
        return [c for c in self.sim.contacts()]

    def close(self):
        self.session.close()


def stop_point(spec: EpisodeSpec):
    """Free point STOP_EDGE from the target's edge with the shortest path from the start."""
    blocked0, origin = load_or_build_map(spec.scene)
    prims = [("cyl", o.x, o.y, RADIUS[o.kind] * o.size) for o in spec.objects]
    w = World(draw_prims(blocked0.copy(), origin, prims), origin)
    t = spec.objects[spec.target]
    fld = w.geodesic(spec.start[:2])
    clear = w.clearance()
    best, bd = None, np.inf
    rr = RADIUS[t.kind] * t.size + STOP_EDGE
    for a in np.linspace(-np.pi, np.pi, 72, endpoint=False):
        p = np.array([t.x + rr * np.cos(a), t.y + rr * np.sin(a)])
        r, c = w.cells(p)
        if not (0 <= r < w.shape[0] and 0 <= c < w.shape[1]) or clear[r, c] < 0.40:
            continue
        if any(edge_dist(p, o) < 0.45 for i, o in enumerate(spec.objects) if i != spec.target):
            continue
        if fld[r, c] < bd:
            best, bd = p, float(fld[r, c])
    return best, bd


class Recorder:
    """Per-tick recording: observation (camera, state) and the command that follows it."""

    def __init__(self, session):
        self.s = session
        self.frames, self.state, self.action, self.pose, self.t = [], [], [], [], []
        self._pending = None
        self._prev_pose = None
        self._prev_cmd = np.zeros(3)
        self._vel = np.zeros(3)

    def observe(self):
        st = self.s.state()
        pose = np.array([st.position[0], st.position[1], st.yaw])
        if self._prev_pose is not None:
            dw = pose[:2] - self._prev_pose[:2]
            c, s = np.cos(pose[2]), np.sin(pose[2])
            dyaw = (pose[2] - self._prev_pose[2] + np.pi) % (2 * np.pi) - np.pi
            self._vel = 0.5 * self._vel + 0.5 * np.array([c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1], dyaw]) / 0.1
        self._prev_pose = pose
        cam = self.s.camera()
        return cam.rgb.copy(), np.r_[self._vel, self._prev_cmd].astype(np.float32), pose

    def tick(self, cmd_applied):
        """Call once per 0.1 s tick, after the command was applied and the sim stepped."""
        if self._pending is not None:
            img, state, pose, t = self._pending
            self.frames.append(img)
            self.state.append(state)
            self.action.append(np.asarray(cmd_applied, np.float32))
            self.pose.append(pose)
            self.t.append(t)
            self._prev_cmd = np.asarray(cmd_applied, float)
        img, state, pose = self.observe()
        self._pending = (img, state, pose, len(self.t) * 0.1)

    def __len__(self):
        return len(self.action)


def seed_grid(grid, scene_id):
    """Pre-load the building's static map (walls, furniture; not the objects) into Phase 2's occupancy grid, as on
    the real dog in Room 101, where the APEx map is loaded before a run. The LiDAR still updates it (the objects)."""
    blocked, origin = load_or_build_map(scene_id)
    rows, cols = np.indices(grid.shape)
    xy = grid.to_xy(rows, cols)
    ij = np.floor((xy - origin) / RES).astype(int)
    r, c = ij[..., 1], ij[..., 0]
    inside = (r >= 0) & (r < blocked.shape[0]) & (c >= 0) & (c < blocked.shape[1])
    b = np.ones(grid.shape, bool)
    b[inside] = blocked[r[inside], c[inside]]
    grid.logodds[:] = np.where(b, 2.0, -1.0).astype(np.float32)
    grid.seen[:] = True


def run_expert(scene: VlaScene, max_steps=600, hold_steps=8, frame_cb=None, verbose=False):
    """Drive with Phase 2's Navigator to the stop point, face the target, hold still; record every tick."""
    from navigation.explorer import Navigator
    from navigation.local import turn_towards
    from navigation.occupancy import OccupancyGrid
    sess = scene.session
    rec = Recorder(sess)
    rec.tick(np.zeros(3))
    goal, _ = stop_point(scene.spec)
    info = {"collision": False, "steps": 0}

    class Done(Exception):
        pass

    def on_tick(nav):
        rec.tick(nav.vel.last if np.any(nav.vel.last) else np.zeros(3))
        info["steps"] += 1
        if frame_cb is not None:
            frame_cb(rec)
        if scene.collided():
            info["collision"] = True
            raise Done()
        if info["steps"] >= max_steps:
            raise Done()

    st = sess.state()
    grid = OccupancyGrid(origin=st.position[:2] - 9.0, size=(18.0, 18.0))
    seed_grid(grid, scene.spec.scene)
    nav = Navigator(sess, grid=grid, verbose=verbose)
    nav.on_tick.append(on_tick)
    ok = False
    try:
        if goal is not None:
            for _ in range(3):
                ok = nav.go_to(goal, timeout=max_steps * 0.1, tol=0.35, final_tol=0.12)
                if ok:
                    break
            t = scene.target
            for _ in range(40):                                        # face the target
                s = sess.state()
                wz, done = turn_towards(s, (t.x, t.y), tol=0.15)
                if done:
                    break
                nav.tick(0.0, 0.0, wz)
            blocked = 0
            for _ in range(40):                                        # creep up to it (safety layer stops it)
                s = sess.state()
                if edge_dist(s.position[:2], t) <= FINAL_EDGE or blocked >= 5:
                    break
                wz, _ = turn_towards(s, (t.x, t.y), tol=0.05)
                nav.tick(0.15, 0.0, wz)
                blocked = blocked + 1 if nav.safety.last["limited"] and abs(nav.vel.last[0]) < 0.02 else 0
            for _ in range(hold_steps):                                 # stop: the dog stands still at the end
                nav.tick(0.0, 0.0, 0.0)
    except Done:
        pass
    sess.stop()
    res = scene.outcome()
    res.update(expert_reached=bool(ok), collision=info["collision"], steps=len(rec),
               stop_point=None if goal is None else np.round(goal, 3).tolist())
    return rec, res
