"""Worlds for goal-reaching: a 5 cm occupancy grid plus the primitive obstacles drawn into it.

Shared by the fast 2-D twin (go2_nav_2d.py, training) and the MuJoCo Go2 evaluation (go2_nav_mujoco.py), so the
same obstacle list can be rasterised for the twin and added as MuJoCo geoms.

Procedural worlds (domain randomisation, every reset of the 2-D twin):
  * room:      a rectangular room 4-9 x 4-8 m with 2-8 random boxes and cylinders inside;
  * corridor:  a 1.3-2.2 m wide corridor, straight or L-shaped, with 0-3 obstacles;
  * house:     one of the simulator's training floor maps (csi_simple_room, scenesmith_house_185/186) plus 0-4
               random boxes / cylinders (only if the maps were built: scripts/build_floor_maps.py).
Goals are random waypoints 1.5-6 m (geodesic) from a random start pose.

Geodesic distance fields use scikit-image's MCP_Geometric on cells the Go2 body fits through (as the Phase 2
goal_env.py, Unitree-Dog-Claude-Dog-/Phase_2_Investigator/navigation/rl/goal_env.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

RES = 0.05
BODY = (0.70, 0.32)                         # Go2 footprint (m), as Phase 2
HERE = Path(__file__).resolve().parent
MAP_DIR = HERE.parent / "training_data" / "floor_maps"
TRAIN_HOUSES = ("csi_simple_room", "scenesmith_house_185", "scenesmith_house_186")


@dataclass
class World:
    blocked: np.ndarray                     # (H, W) bool, True = obstacle / outside
    origin: np.ndarray                      # (2,) xy of cell (0, 0)'s corner
    kind: str = "room"
    base: str = ""                          # house / building id, if any
    prims: list = field(default_factory=list)   # added obstacles: ("box", cx, cy, sx, sy, yaw) | ("cyl", cx, cy, r)
    res: float = RES

    @property
    def shape(self):
        return self.blocked.shape

    def cells(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / self.res).astype(int)
        return ij[..., 1], ij[..., 0]

    def xy(self, r, c):
        return self.origin + (np.array([c, r], float) + 0.5) * self.res

    def clearance(self):
        if not hasattr(self, "_clear"):
            self._clear = ndimage.distance_transform_edt(~self.blocked) * self.res
        return self._clear

    def geodesic(self, goal_xy, half_width=BODY[1] / 2 + 0.02):
        """Shortest-path distance (m) from every cell to the goal for the Go2 body (cells with clearance below
        half_width are impassable)."""
        from skimage.graph import MCP_Geometric
        clear = self.clearance()
        cost = np.where(clear >= half_width, 1.0, np.inf)
        r, c = self.cells(goal_xy)
        field_, _ = MCP_Geometric(cost).find_costs([(int(r), int(c))])
        return field_ * self.res


# ------------------------------------------------------------------------------------------- rasterising
def draw_prims(blocked, origin, prims, res=RES):
    H, W = blocked.shape
    ys = origin[1] + (np.arange(H) + 0.5) * res
    xs = origin[0] + (np.arange(W) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    for p in prims:
        if p[0] == "box":
            _, cx, cy, sx, sy, yaw = p
            c, s = np.cos(yaw), np.sin(yaw)
            u = (X - cx) * c + (Y - cy) * s
            v = -(X - cx) * s + (Y - cy) * c
            blocked |= (np.abs(u) <= sx / 2) & (np.abs(v) <= sy / 2)
        else:
            _, cx, cy, r = p
            blocked |= (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2
    return blocked


def random_prims(rng, n, free_xy, keep_out=(), box=(0.2, 1.0), cyl=(0.10, 0.40)):
    """n random boxes / cylinders centred on free cells, not within 0.7 m of the keep_out points."""
    prims = []
    for _ in range(n * 10):
        if len(prims) >= n:
            break
        cx, cy = free_xy[rng.integers(len(free_xy))]
        if any(np.hypot(cx - k[0], cy - k[1]) < 0.7 for k in keep_out):
            continue
        if rng.random() < 0.55:
            sx, sy = rng.uniform(*box, 2)
            prims.append(("box", float(cx), float(cy), float(sx), float(sy), float(rng.uniform(0, np.pi))))
        else:
            prims.append(("cyl", float(cx), float(cy), float(rng.uniform(*cyl))))
    return prims


def room_world(rng):
    w, h = rng.uniform(4, 9), rng.uniform(4, 8)
    pad = 0.3
    W, H = int((w + 2 * pad) / RES), int((h + 2 * pad) / RES)
    origin = np.array([-pad, -pad])
    blocked = np.ones((H, W), bool)
    p = int(pad / RES)
    blocked[p:H - p, p:W - p] = False
    free = np.argwhere(~blocked)
    free_xy = origin + (free[:, ::-1] + 0.5) * RES
    prims = random_prims(rng, int(rng.integers(2, 9)), free_xy)
    return World(draw_prims(blocked, origin, prims), origin, "room", "", prims)


def corridor_world(rng):
    width, l1 = rng.uniform(1.3, 2.2), rng.uniform(6, 11)
    L = rng.random() < 0.5
    l2 = rng.uniform(4, 8) if L else 0.0
    pad = 0.3
    Wm = l1 + 2 * pad
    Hm = (l2 + width if L else width) + 2 * pad
    W, H = int(Wm / RES), int(Hm / RES)
    origin = np.array([-pad, -pad])
    blocked = np.ones((H, W), bool)
    p = int(pad / RES)
    wc = int(width / RES)
    blocked[p:p + wc, p:W - p] = False                         # along x
    if L:
        x0 = W - p - wc
        blocked[p:H - p, x0:W - p] = False                    # up the far end
    free = np.argwhere(~blocked)
    free_xy = origin + (free[:, ::-1] + 0.5) * RES
    prims = random_prims(rng, int(rng.integers(0, 4)), free_xy, box=(0.2, 0.5), cyl=(0.1, 0.25))
    return World(draw_prims(blocked, origin, prims), origin, "corridor", "", prims)


_HOUSES = {}


def house_world(rng, name=None):
    names = [n for n in TRAIN_HOUSES if (MAP_DIR / f"{n}.npz").exists()]
    if not names:
        return None
    name = name or names[int(rng.integers(len(names)))]
    if name not in _HOUSES:
        z = np.load(MAP_DIR / f"{name}.npz")
        _HOUSES[name] = (~z["free"], np.asarray(z["origin"], float))
    blocked0, origin = _HOUSES[name]
    free = np.argwhere(~blocked0)
    free_xy = origin + (free[:, ::-1] + 0.5) * RES
    prims = random_prims(rng, int(rng.integers(0, 5)), free_xy)
    return World(draw_prims(blocked0.copy(), origin, prims), origin, "house", name, prims)


def random_world(rng, mix=(0.45, 0.25, 0.30)):
    """Sample a world kind with probabilities (room, corridor, house); falls back to room if no house maps."""
    k = rng.choice(3, p=np.asarray(mix) / np.sum(mix))
    if k == 2:
        w = house_world(rng)
        if w is not None:
            return w
        k = 0
    return room_world(rng) if k == 0 else corridor_world(rng)


def sample_start_goal(world, rng, dist=(1.5, 6.0), tries=60, min_clear=BODY[0] / 2 + 0.05):
    """(start_xy, start_yaw, goal_xy, geodesic field, shortest path length) or None.
    Start and goal need room to turn on the spot (clearance >= min_clear, default half length + 5 cm)."""
    clear = world.clearance()
    ok = clear >= min_clear
    lab, n = ndimage.label(ok)
    if n == 0:
        return None
    big = lab == 1 + int(np.argmax(ndimage.sum(ok, lab, range(1, n + 1))))
    cells = np.argwhere(big)
    if len(cells) < 30:
        return None
    for _ in range(tries):
        g = cells[rng.integers(len(cells))]
        goal = world.xy(*g)
        fld = world.geodesic(goal)
        d = fld[cells[:, 0], cells[:, 1]]
        cand = cells[(d >= dist[0]) & (d <= dist[1])]
        if len(cand) == 0:
            continue
        s = cand[rng.integers(len(cand))]
        return world.xy(*s), float(rng.uniform(-np.pi, np.pi)), goal, fld, float(fld[s[0], s[1]])
    return None
