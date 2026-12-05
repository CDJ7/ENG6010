"""Q2 videos: front camera (what the policy sees) next to a top-down map (objects, target ring, path so far).

    python scripts/make_videos.py expert --episodes 0 7 21 40 --name expert_demos        # recorded expert demos
    python scripts/make_videos.py eval --tag sim_only --split test_scene --name vla_test_scene
    python scripts/make_videos.py eval --tag sim_only --split test_scene --only-failures --name vla_failures

Writes media/<name>.mp4 (+ a short GIF). Expert clips come from training_data/raw_sim/<split>/ep_XXXX/; VLA clips
from results/videos/<tag>/ (written by scripts/evaluate.py --video N).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
import numpy as np  # noqa: E402

from envs.objects import COLORS, RADIUS, Obj  # noqa: E402
from envs.vla_scene import load_or_build_map  # noqa: E402
from q1envs.world import RES  # noqa: E402  (registered by envs.vla_scene)

from common.video import put_text, write_gif, write_mp4  # noqa: E402

MEDIA = Q2 / "media"


_BG = {}


def topdown(scene, objects, target, poses, k, size=480):
    import cv2
    key = (scene, id(objects), size)
    P = np.asarray(poses)
    pts = np.vstack([P[:, :2], [[o.x, o.y] for o in objects]])
    lo, hi = pts.min(0) - 1.2, pts.max(0) + 1.2
    span = float(max(hi - lo))
    lo = (lo + hi) / 2 - span / 2
    s = size / span

    def px(xy):
        return int((xy[0] - lo[0]) * s), int(size - 1 - (xy[1] - lo[1]) * s)

    if key not in _BG:
        blocked, origin = load_or_build_map(scene)
        bg = np.full((size, size, 3), 245, np.uint8)
        yy, xx = np.mgrid[0:size, 0:size]
        wx = lo[0] + (xx + 0.5) / s
        wy = lo[1] + (size - 1 - yy + 0.5) / s
        c = np.floor((wx - origin[0]) / RES).astype(int)
        r = np.floor((wy - origin[1]) / RES).astype(int)
        ok = (r >= 0) & (r < blocked.shape[0]) & (c >= 0) & (c < blocked.shape[1])
        wall = np.zeros((size, size), bool)
        wall[ok] = blocked[r[ok], c[ok]]
        bg[wall] = (70, 70, 80)
        _BG[key] = bg
    img = _BG[key].copy()
    for i, o in enumerate(objects):
        col = tuple(int(255 * v) for v in COLORS[o.color])
        rad = max(3, int(RADIUS[o.kind] * o.size * s))
        cv2.circle(img, px((o.x, o.y)), rad, col, -1)
        if i == target:
            cv2.circle(img, px((o.x, o.y)), int((RADIUS[o.kind] * o.size + 0.75) * s), (40, 170, 60), 1)
            cv2.circle(img, px((o.x, o.y)), rad + 2, (0, 0, 0), 2)
    if k > 0:
        cv2.polylines(img, [np.array([px(p) for p in P[:k + 1, :2]], np.int32)], False, (30, 90, 220), 2)
    x, y, yaw = P[min(k, len(P) - 1)]
    c, si = np.cos(yaw), np.sin(yaw)
    corners = [(x + c * u - si * v, y + si * u + c * v) for u, v in ((0.35, 0.16), (0.35, -0.16), (-0.35, -0.16), (-0.35, 0.16))]
    cv2.fillPoly(img, [np.array([px(p) for p in corners], np.int32)], (220, 60, 60))
    cv2.line(img, px((x, y)), px((x + 0.5 * c, y + 0.5 * si)), (255, 255, 255), 2)
    return img


def compose(frames, poses, scene, objects, target, lines_fn):
    import cv2
    for k, f in enumerate(frames):
        cam = cv2.resize(f, (640, 480), interpolation=cv2.INTER_LINEAR)
        put_text(cam, lines_fn(k), (8, 22), 0.55)
        yield np.hstack([cam, topdown(scene, objects, target, poses, k)])


def title_card(text_lines, n=15):
    img = np.zeros((480, 1120, 3), np.uint8)
    put_text(img, text_lines, (40, 200), 0.8)
    for _ in range(n):
        yield img


def _reader(path):
    import imageio.v2 as imageio
    r = imageio.get_reader(str(path))
    try:
        for f in r:
            yield f
    finally:
        r.close()


def expert(a):
    for i in a.episodes:
        d = Q2 / "training_data" / "raw_sim" / a.split / f"ep_{i:04d}"
        m = json.loads((d / "meta.json").read_text())
        z = np.load(d / "data.npz")
        objs = [Obj(**o) for o in m["objects"]]
        yield from title_card([f"Expert demonstration ({m['scene']})", f"'{m['instruction']}'"])
        last = None
        for last in compose(_reader(d / "frames.mp4"), z["pose"], m["scene"], objs, m["target"],
                            lambda k, m=m: [f"'{m['instruction']}'", f"t = {k / 10:4.1f} s   expert (knows the target position)"]):
            yield last
        for _ in range(10):
            yield last
        print(i, m["instruction"], "success" if m["expert"]["success"] else "failure", flush=True)


def evaluation(a):
    vd = Q2 / "results" / "videos" / a.tag
    n = 0
    for v in sorted(vd.glob(f"{a.split}_ep*.mp4")):
        z = np.load(v.with_suffix(".npz"))
        spec, r = json.loads(str(z["spec"])), json.loads(str(z["result"]))
        if a.only_failures and r["success"]:
            continue
        task = str(z["task"])
        objs = [Obj(**o) for o in spec["objects"]]
        verdict = "SUCCESS" if r["success"] else ("WRONG OBJECT" if r["wrong_object"] else
                                                  ("COLLISION" if r["collision"] else "FAILURE"))
        yield from title_card([f"SmolVLA ({a.tag}), {spec['scene']}", f"instruction: '{task}'" if task else "blank instruction",
                               f"target: {objs[spec['target']].name}"])
        last = None
        for last in compose(_reader(v), z["pose"], spec["scene"], objs, spec["target"],
                            lambda k: [f"t = {k / 10:4.1f} s   SmolVLA"]):
            yield last
        end = last.copy()
        put_text(end, [f"{verdict}: {r['target_edge_m']:.2f} m from the target's edge"], (8, 450), 0.7)
        for _ in range(15):
            yield end
        print(v.name, verdict, flush=True)
        n += 1
        if a.max_clips and n >= a.max_clips:
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("expert")
    e.add_argument("--episodes", type=int, nargs="+", default=[0, 7, 21, 40])
    e.add_argument("--split", default="train")
    e.add_argument("--name", default="expert_demos")
    v = sub.add_parser("eval")
    v.add_argument("--tag", required=True)
    v.add_argument("--split", default="test_scene")
    v.add_argument("--only-failures", action="store_true")
    v.add_argument("--max-clips", type=int, default=0)
    v.add_argument("--name", required=True)
    for p in (e, v):
        p.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    a = ap.parse_args()
    import cv2
    gif, count = [], [0]

    def stream():
        for f in (expert(a) if a.cmd == "expert" else evaluation(a)):
            if count[0] % 3 == 0 and len(gif) < 120:                # small GIF preview, frames kept downscaled
                gif.append(cv2.resize(f, (560, 240), interpolation=cv2.INTER_AREA))
            count[0] += 1
            yield f
    MEDIA.mkdir(exist_ok=True)
    write_mp4(stream(), MEDIA / f"{a.name}.mp4", fps=10)            # streamed: never holds the whole video
    if not count[0]:
        raise SystemExit("no clips")
    write_gif(gif, MEDIA / f"{a.name}.gif", fps=10, every=1, width=560)
    print("wrote", MEDIA / f"{a.name}.mp4", count[0], "frames")


if __name__ == "__main__":
    main()
