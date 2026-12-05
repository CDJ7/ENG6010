"""Target objects, scene sampling and instructions for Q2 (language-instructed navigation to objects).

Objects are things that can really be placed in Room 101 (the list is a default until the user confirms what
they have; change OBJECTS / COLORS here and re-collect):
    box         0.35-0.45 m cube                         colours: red, blue, green, yellow
    chair       seat 0.45 x 0.45 m at 0.45 m + backrest  colours: black, brown, blue
    cone        traffic cone 0.5 m (tapered cylinders)   colours: orange
    trash can   cylinder r 0.18 m, 0.6 m tall            colours: grey, black, green

A scene = a simulator environment + 3-5 objects at random free places (>= 1.0 m apart), one of them the
target. Distractors have a different colour and / or type, and often share one attribute with the target,
so the instruction must be read (e.g. target "red box" with a "blue box" and a "red chair" around).
Instructions come from templates with paraphrases; a held-out set of phrasings is used only for testing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

COLORS = {
    "red": (0.80, 0.10, 0.10), "blue": (0.12, 0.30, 0.85), "green": (0.10, 0.60, 0.20),
    "yellow": (0.92, 0.80, 0.10), "orange": (0.95, 0.45, 0.05), "black": (0.08, 0.08, 0.08),
    "brown": (0.45, 0.28, 0.12), "grey": (0.50, 0.50, 0.52),
}
OBJECTS = {
    "box": ["red", "blue", "green", "yellow"],
    "chair": ["black", "brown", "blue"],
    "cone": ["orange"],
    "trash can": ["grey", "black", "green"],
}
RADIUS = {"box": 0.30, "chair": 0.35, "cone": 0.20, "trash can": 0.20}     # footprint radius (m)

TRAIN_TEMPLATES = [
    "go to the {c} {o}",
    "walk to the {c} {o}",
    "navigate to the {c} {o}",
    "go to the {c} {o} and stop",
    "find the {c} {o}",
    "head to the {o} that is {c}",
    "walk over to the {c} {o} and stop in front of it",
    "move to the {c} {o}",
]
TURN_TEMPLATES = ["turn around and go to the {c} {o}", "turn around and stop at the {c} {o}"]
TEST_TEMPLATES = [                      # never used for training
    "please approach the {c} {o}",
    "make your way to the {c} {o}",
    "stop next to the {c} {o}",
]
SCENES_TRAIN = ("csi_simple_room", "csi_apartment", "scenesmith_house_185")
SCENES_TEST = ("csi_office", "scenesmith_house_186")


@dataclass
class Obj:
    kind: str
    color: str
    x: float
    y: float
    yaw: float
    size: float = 1.0          # scale jitter

    @property
    def name(self):
        return f"{self.color} {self.kind}"

    def to_dict(self):
        return asdict(self)


def instruction(target: Obj, rng, split="train", behind=False):
    if split == "test":
        t = TEST_TEMPLATES[rng.integers(len(TEST_TEMPLATES))]
    elif behind and rng.random() < 0.6:
        t = TURN_TEMPLATES[rng.integers(len(TURN_TEMPLATES))]
    else:
        t = TRAIN_TEMPLATES[rng.integers(len(TRAIN_TEMPLATES))]
    return t.format(c=target.color, o=target.kind)


def sample_objects(rng, free_xy, n=(3, 6), min_sep=1.2, keep_out=()):
    """Target first, then distractors that share colour or type with it at least once."""
    kinds = list(OBJECTS)
    tk = kinds[rng.integers(len(kinds))]
    tc = OBJECTS[tk][rng.integers(len(OBJECTS[tk]))]
    want = [(tk, tc)]
    m = int(rng.integers(*n))
    tries = 0
    while len(want) < m and tries < 100:
        tries += 1
        r = rng.random()
        if r < 0.35 and len(OBJECTS[tk]) > 1:                       # same type, other colour
            k, c = tk, [x for x in OBJECTS[tk] if x != tc][rng.integers(len(OBJECTS[tk]) - 1)]
        elif r < 0.65:                                              # same colour, other type (if it exists)
            opts = [k for k in kinds if k != tk and tc in OBJECTS[k]]
            if not opts:
                continue
            k, c = opts[rng.integers(len(opts))], tc
        else:
            k = kinds[rng.integers(len(kinds))]
            c = OBJECTS[k][rng.integers(len(OBJECTS[k]))]
        if (k, c) not in want:
            want.append((k, c))
    objs = []
    for k, c in want:
        for _ in range(200):
            x, y = free_xy[rng.integers(len(free_xy))]
            if all(np.hypot(x - o.x, y - o.y) > min_sep for o in objs) and \
                    all(np.hypot(x - p[0], y - p[1]) > 1.0 for p in keep_out):
                objs.append(Obj(k, c, float(x), float(y), float(rng.uniform(-np.pi, np.pi)),
                                float(rng.uniform(0.9, 1.1))))
                break
    return objs


def object_xml(o: Obj, i: int, color_jitter=0.0, rng=None):
    """MuJoCo geoms for one object (group 0: seen by the camera and LiDAR, collides)."""
    base = np.array(COLORS[o.color])
    if rng is not None and color_jitter:
        base = np.clip(base * rng.uniform(1 - color_jitter, 1 + color_jitter, 3), 0, 1)
    rgba = f"{base[0]:.3f} {base[1]:.3f} {base[2]:.3f} 1"
    s, q = o.size, f"{np.cos(o.yaw / 2):.5f} 0 0 {np.sin(o.yaw / 2):.5f}"
    n = f"q2obj{i}"
    if o.kind == "box":
        h = 0.20 * s
        return f'<body name="{n}" pos="{o.x:.3f} {o.y:.3f} 0" quat="{q}"><geom type="box" pos="0 0 {h:.3f}" size="{h:.3f} {h:.3f} {h:.3f}" rgba="{rgba}"/></body>'
    if o.kind == "trash can":
        r, h = 0.18 * s, 0.30 * s
        rim = " ".join(f"{v * 0.7:.3f}" for v in base) + " 1"
        return (f'<body name="{n}" pos="{o.x:.3f} {o.y:.3f} 0"><geom type="cylinder" pos="0 0 {h:.3f}" size="{r:.3f} {h:.3f}" rgba="{rgba}"/>'
                f'<geom type="cylinder" pos="0 0 {2 * h:.3f}" size="{r + 0.015:.3f} 0.02" rgba="{rim}"/></body>')
    if o.kind == "cone":
        parts = []
        for k in range(5):
            r = (0.17 - 0.03 * k) * s
            z = (0.05 + 0.1 * k) * s
            col = "0.95 0.95 0.95 1" if k == 2 else rgba
            parts.append(f'<geom type="cylinder" pos="0 0 {z:.3f}" size="{r:.3f} {0.05 * s:.3f}" rgba="{col}"/>')
        parts.append(f'<geom type="box" pos="0 0 0.01" size="{0.2 * s:.3f} {0.2 * s:.3f} 0.01" rgba="{rgba}"/>')
        return f'<body name="{n}" pos="{o.x:.3f} {o.y:.3f} 0">' + "".join(parts) + "</body>"
    # chair: seat, 4 legs, backrest
    w, hs = 0.22 * s, 0.45 * s
    legs = "".join(f'<geom type="cylinder" pos="{dx * (w - 0.02):.3f} {dy * (w - 0.02):.3f} {hs / 2:.3f}" size="0.02 {hs / 2:.3f}" rgba="{rgba}"/>'
                   for dx in (-1, 1) for dy in (-1, 1))
    return (f'<body name="{n}" pos="{o.x:.3f} {o.y:.3f} 0" quat="{q}">'
            f'<geom type="box" pos="0 0 {hs:.3f}" size="{w:.3f} {w:.3f} 0.025" rgba="{rgba}"/>{legs}'
            f'<geom type="box" pos="{-w + 0.02:.3f} 0 {hs + 0.22 * s:.3f}" size="0.02 {w:.3f} {0.22 * s:.3f}" rgba="{rgba}"/></body>')


def lighting_xml(rng):
    """A random extra light: brightness and direction vary per episode (domain randomisation)."""
    d = rng.uniform(0.25, 0.75)
    a = rng.uniform(0, 2 * np.pi)
    return (f'<light name="q2light" pos="{3 * np.cos(a):.2f} {3 * np.sin(a):.2f} 3.0" dir="{-np.cos(a):.2f} {-np.sin(a):.2f} -1" '
            f'diffuse="{d:.2f} {d:.2f} {d * rng.uniform(0.85, 1.0):.2f}" castshadow="false"/>')
