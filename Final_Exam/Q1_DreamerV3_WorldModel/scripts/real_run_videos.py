"""Log-replay videos of the real Go2 DreamerV3 runs (README section 10.2), from results/deploy/<run>/log.jsonl.

    ~/go2venv/bin/python scripts/real_run_videos.py

The deploy logs hold the odometry pose, goal, nearest LiDAR distances, the actor's action, the command sent after the
safety layer, and whether the safety layer changed it; not the full point cloud. So each video shows, in the start
frame (S at the origin, x forward, y left): the paths of the counted runs for one goal, drawn together in real time,
the 0.35 m success circle around the taped goal mark, and red dots where the safety layer changed the command.
Obstacles are not drawn (their positions were not measured).

Writes media/q1_real_<goal>.mp4 / .gif per goal, media/q1_real_runs.png (all counted runs) and
media/q1_real_runs.json (which runs, results from summary.json and real/lab_sheet_s1.csv).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import Q1, write_json  # noqa: E402

sys.path.insert(0, str(Q1.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common.video import put_text, write_gif, write_mp4  # noqa: E402

COUNTED = {"G1": ["G1_try1", "G1_try2", "G1_try3", "G1_try5"],
           "G2": ["G2_try5", "G2_try6", "G2_try7", "G2_try8"],
           "G3": ["G3_try1", "G3_try2", "G3_try3", "G3_try4", "G3_try5"],
           "G4": ["G4_try6", "G4_try7", "G4_try8"]}
OBST = {"G1": "no obstacles", "G2": "one box on the line at 1.5 m", "G3": "two boxes, ~1 m gap",
        "G4": "a chair and a bin"}
COLORS = [(230, 120, 30), (40, 170, 40), (200, 60, 200), (30, 160, 230), (60, 60, 60)]  # BGR
SIZE, SCALE, ORIGIN = 520, 120.0, (80, 260)  # px per metre; S at (80, 260) px: x forward = right, y left = up
GOAL = np.array([3.0, 0.0])


def load(run):
    d = Q1 / "results" / "deploy" / run
    rows = [json.loads(l) for l in open(d / "log.jsonl")]
    p = np.array([r["pose"] for r in rows])
    x0, y0, t0 = p[0]
    c, s = np.cos(t0), np.sin(t0)
    dx, dy = p[:, 0] - x0, p[:, 1] - y0
    xy = np.c_[c * dx + s * dy, -s * dx + c * dy]
    return {"t": np.array([r["t"] for r in rows]), "xy": xy, "yaw": p[:, 2] - t0,
            "int": np.array([r["intervention"] for r in rows]), "summary": json.loads((d / "summary.json").read_text())}


def px(xy):
    return int(ORIGIN[0] + xy[0] * SCALE), int(ORIGIN[1] - xy[1] * SCALE)


def background(title):
    img = np.full((SIZE, SIZE, 3), 255, np.uint8)
    for m in np.arange(-2, 4.01, 0.5):
        a = int(ORIGIN[0] + m * SCALE)
        b = int(ORIGIN[1] - m * SCALE)
        col = (225, 225, 225) if m % 1 else (200, 200, 200)
        cv2.line(img, (a, 0), (a, SIZE), col, 1)
        cv2.line(img, (0, b), (SIZE, b), col, 1)
    cv2.line(img, px((0, 0)), px(GOAL), (150, 150, 255), 1, cv2.LINE_AA)  # the S-goal line
    cv2.circle(img, px(GOAL), int(0.35 * SCALE), (60, 60, 230), 2, cv2.LINE_AA)
    cv2.drawMarker(img, px((0, 0)), (0, 0, 0), cv2.MARKER_CROSS, 18, 2)
    put_text(img, ["S"], org=(px((0, 0))[0] - 22, px((0, 0))[1] + 26), scale=0.5)
    put_text(img, ["goal (tape)"], org=(px(GOAL)[0] - 40, px(GOAL)[1] - 50), scale=0.45)
    put_text(img, [title], org=(8, SIZE - 12), scale=0.5)
    return img


def draw(img, run, k, color, label):
    xy = run["xy"][: k + 1]
    pts = np.array([px(q) for q in xy], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, color, 2, cv2.LINE_AA)
    for q in xy[run["int"][: k + 1]][::3]:
        cv2.circle(img, px(q), 2, (0, 0, 220), -1)
    p, yaw = xy[-1], run["yaw"][k]
    cv2.circle(img, px(p), 7, color, -1, cv2.LINE_AA)
    tip = p + 0.25 * np.array([np.cos(yaw), np.sin(yaw)])
    cv2.arrowedLine(img, px(p), px(tip), (0, 0, 0), 2, cv2.LINE_AA, tipLength=0.4)
    cv2.putText(img, label, (px(p)[0] + 8, px(p)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def main():
    sheet = {r["run"]: r for r in csv.DictReader(open(Q1 / "real" / "lab_sheet_s1.csv"))}
    media = Q1 / "media"
    out, still = {}, background("Real Go2, DreamerV3 + safety layer: all 16 counted runs")
    for gi, (g, names) in enumerate(COUNTED.items()):
        runs = [load(n) for n in names]
        t_end = max(r["t"][-1] for r in runs)
        frames = []
        for t in np.arange(0.0, t_end + 1.0, 0.1):
            img = background(f"Real Go2 {g} ({OBST[g]}): DreamerV3 + safety layer")
            lines = [f"t = {t:4.1f} s"]
            for i, (n, r) in enumerate(zip(names, runs)):
                k = int(np.searchsorted(r["t"], t, side="right")) - 1
                k = max(0, min(k, len(r["t"]) - 1))
                draw(img, r, k, COLORS[i], n.split("_")[1])
                done = t >= r["t"][-1]
                tape = sheet.get(n, {}).get("tape_dist_to_goal_m", "")
                lines.append(f"{n}: " + (f"{r['summary']['result']}, tape {tape} m" if done else "driving"))
            put_text(img, lines, org=(8, 20), scale=0.45)
            put_text(img, ["red dots: safety layer changed the command"], org=(8, SIZE - 36), scale=0.4)
            frames.append(img)
        frames += [frames[-1]] * 20
        frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]  # drawn in BGR, the writers take RGB
        mp4, gif = media / f"q1_real_{g}.mp4", media / f"q1_real_{g}.gif"
        write_mp4(frames, mp4, fps=10)
        write_gif(frames, gif, fps=10, every=3, width=400)
        for i, (n, r) in enumerate(zip(names, runs)):
            draw(still, r, len(r["t"]) - 1, COLORS[gi], g)
        out[g] = [{"run": n, "result": r["summary"]["result"], "final_dist_odometry_m": r["summary"]["final_dist_m"],
                   "seconds": r["summary"]["seconds"], "tape_dist_to_goal_m": sheet.get(n, {}).get("tape_dist_to_goal_m"),
                   "policy": r["summary"].get("policy", "raw")} for n, r in zip(names, runs)]
        print(g, mp4.name, len(frames), "frames")
    put_text(still, [f"{g}: {OBST[g]}" for g in COUNTED], org=(8, 20), scale=0.45)
    for gi, g in enumerate(COUNTED):
        cv2.circle(still, (SIZE - 20, 16 + 22 * gi), 6, COLORS[gi], -1)
    cv2.imwrite(str(media / "q1_real_runs.png"), still)
    import imageio.v2 as imageio
    import shutil
    for g, names in COUNTED.items():                   # the dog's own front camera, where it was recorded
        for n in names:
            src = Q1 / "results" / "deploy" / n / "front.mp4"
            if src.exists():
                shutil.copy(src, media / f"q1_real_dogcam_{n}.mp4")
                frames = [f for f in imageio.get_reader(str(src))]
                write_gif(frames, media / f"q1_real_dogcam_{n}.gif", fps=10, every=3, width=360)
                print("dog camera", n, len(frames), "frames")
    write_json(media / "q1_real_runs.json", out)


if __name__ == "__main__":
    main()
