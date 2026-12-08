"""One video per question of every valid real-Go2 run, for YouTube.

    ~/venv_vla/bin/python media_youtube/make_real_run_videos.py          # from Final_Exam/
Writes media_youtube/Q1_real_go2_runs.mp4 and media_youtube/Q2_real_go2_runs.mp4 (1280 x 720, 20 fps).

Q1: per course G1-G4 a card with every counted run (tape and odometry, from media/q1_real_runs.json) and the log
replay of those runs (media/q1_real_G*.mp4), then the three runs filmed by the dog's own front camera.
Q2: the valid runs from results/deploy (results from real/lab_sheet_s1.csv): the VLA alone, the first
detector-guided runs, then the six final counted runs with the operator window. Runs marked INVALID, DISCARDED or
EXCLUDED in their folder name are left out (reasons in results/deploy/NOTES.md), as is the bystander-only
G1_try4 camera video of Q1. Runs longer than 15 s are shown at 2x (marked on screen).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import imageio.v2 as iio
import numpy as np

FE = Path(__file__).resolve().parents[1]
Q1, Q2 = FE / "Q1_DreamerV3_WorldModel", FE / "Q2_VLA_Navigation"
OUT = FE / "media_youtube"
W, H, FPS = 1280, 720, 20
CARD_S = 3.5
YELLOW, WHITE, GREEN, RED, GREY = (0, 220, 255), (240, 240, 240), (80, 210, 110), (80, 90, 240), (170, 170, 170)


def card(lines):
    """lines: [(text, scale, colour)], centred; BGR."""
    img = np.full((H, W, 3), 18, np.uint8)
    total = sum(int(48 * s) + 22 for _, s, _ in lines)
    y = (H - total) // 2 + 30
    for s, sc, col in lines:
        (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
        cv2.putText(img, s, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2, cv2.LINE_AA)
        y += int(48 * sc) + 22
    return img


def fit(frame_rgb, banner):
    """Letterbox an RGB frame into W x H (BGR out) with a banner line at the bottom."""
    f = cv2.cvtColor(np.asarray(frame_rgb), cv2.COLOR_RGB2BGR)
    h, w = f.shape[:2]
    k = min(W / w, (H - 40) / h)
    f = cv2.resize(f, (int(w * k), int(h * k)), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    img = np.full((H, W, 3), 0, np.uint8)
    y0, x0 = (H - 40 - f.shape[0]) // 2, (W - f.shape[1]) // 2
    img[y0:y0 + f.shape[0], x0:x0 + f.shape[1]] = f
    cv2.putText(img, banner, (12, H - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.62, YELLOW, 1, cv2.LINE_AA)
    return img


class Writer:
    def __init__(self, path):
        self.w = iio.get_writer(str(path), fps=FPS, codec="libx264", quality=7, macro_block_size=8)
        self.path, self.n = path, 0

    def add(self, bgr, times=1):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for _ in range(times):
            self.w.append_data(rgb)
            self.n += 1

    def card(self, lines):
        self.add(card(lines), int(CARD_S * FPS))

    def clip(self, path, banner, speed=None):
        """Source at 10 fps: 1x = each frame twice at 20 fps, 2x = each frame once."""
        frames = 0
        rd = iio.get_reader(str(path))
        fps = rd.get_meta_data().get("fps", 10)
        dur = rd.count_frames() / fps if hasattr(rd, "count_frames") else 0
        if speed is None:
            speed = 2 if dur > 15 else 1
        rep = max(1, round(FPS / fps / speed))
        lab = banner + ("   [2x speed]" if speed == 2 else "")
        for f in iio.get_reader(str(path)):
            self.add(fit(f, lab), rep)
            frames += 1
        return frames

    def close(self):
        self.w.close()
        print(f"wrote {self.path} ({self.n / FPS:.0f} s)")


def q1():
    runs = json.loads((Q1 / "media" / "q1_real_runs.json").read_text())
    courses = {"G1": "no obstacles", "G2": "one box on the line at 1.5 m", "G3": "two boxes, ~1 m gap",
               "G4": "a chair and a bin"}
    n = sum(len(v) for v in runs.values())
    ok_tape = sum(1 for v in runs.values() for r in v if r.get("tape_dist_to_goal_m") not in (None, "")
                  and float(r["tape_dist_to_goal_m"]) <= 0.35)
    w = Writer(OUT / "Q1_real_go2_runs.mp4")
    w.card([("ENG 6010 Final Exam - Question 1", 1.1, YELLOW),
            ("DreamerV3 world model on the real Unitree Go2", 1.0, WHITE),
            ("trained only in simulation; Wi-Fi link + LiDAR safety layer; goal taped 3 m ahead", 0.7, GREY),
            (f"{ok_tape} / {n} runs stopped within 0.35 m of the goal (tape)", 0.9, GREEN),
            ("Part 1: log replays of every counted run   Part 2: the dog's own camera", 0.7, GREY)])
    for g, desc in courses.items():
        rs = runs.get(g, [])
        lines = [(f"Course {g}: {desc}", 1.0, YELLOW), (f"{len(rs)} counted runs", 0.75, WHITE)]
        for r in rs:
            tape = r.get("tape_dist_to_goal_m") or "-"
            good = tape != "-" and float(tape) <= 0.35
            lines.append((f"{r['run']}: {r['result']}, {r['seconds']} s, tape {tape} m, odometry "
                          f"{r['final_dist_odometry_m']} m ({r['policy']})", 0.6, GREEN if good else RED))
        w.card(lines)
        w.clip(Q1 / "media" / f"q1_real_{g}.mp4", f"Q1 real Go2 - course {g} ({desc}): log replay of the counted runs",
               speed=1)
    w.card([("Part 2: the dog's own front camera", 1.0, YELLOW),
            ("three runs, one per course with a camera recording", 0.75, GREY)])
    for name, g in [("G1_try5", "G1"), ("G2_try8", "G2"), ("G3_try5", "G3")]:
        r = next(x for x in runs[g] if x["run"] == name)
        w.card([(f"{name} - course {g}: {courses[g]}", 1.0, YELLOW),
                (f"{r['result']} in {r['seconds']} s", 0.8, WHITE),
                (f"tape: {r['tape_dist_to_goal_m']} m from the goal", 0.8, GREEN)])
        w.clip(Q1 / "media" / f"q1_real_dogcam_{name}.mp4", f"Q1 real Go2 - {name}: the dog's front camera", speed=1)
    w.close()


def q2():
    sheet = {r["run"]: r for r in csv.DictReader(open(Q2 / "real" / "lab_sheet_s1.csv"))}
    D = Q2 / "results" / "deploy"
    sections = [
        ("Part 1: the VLA alone (SmolVLA sim+real v2)", "the model drives on its own; front camera",
         ["L2_sim_real_v2_00", "L2_sim_real_v2_01"]),
        ("Part 2: VLA + YOLO-World detector, first runs (v2 model)", "operator window: camera, detections, VLA plan, commands",
         ["L2_sim_real_v2_det_00", "L2_sim_real_v2_det_01"]),
        ("Part 3: final counted runs (SmolVLA v3 + YOLO-World)", "operator window: camera, detections, VLA plan, commands",
         ["L2_sim_real_v3_det_00", "L2_sim_real_v3_det_01", "L2_sim_real_v3_det_03", "L2_sim_real_v3_det_10",
          "L2_sim_real_v3_det_12", "L2_sim_real_v3_det_13"]),
    ]
    final = [sheet[r] for r in sections[2][2] if r in sheet]
    ok = sum(r["success(y/n)"].strip() == "y" for r in final)
    w = Writer(OUT / "Q2_real_go2_runs.mp4")
    w.card([("ENG 6010 Final Exam - Question 2", 1.1, YELLOW),
            ("SmolVLA language navigation on the real Unitree Go2", 1.0, WHITE),
            ("\"go to the blue bin\": walk to the named object and stop in front of it", 0.7, GREY),
            (f"final runs: {ok} / {len(final)} stopped within 0.75 m of the target (tape)", 0.9, GREEN),
            ("objects: red box, black backpack, blue bin", 0.7, GREY)])
    for title, sub, runs in sections:
        w.card([(title, 0.95, YELLOW), (sub, 0.7, GREY)])
        for run in runs:
            d = D / run
            summ = json.loads((d / "summary.json").read_text())
            r = sheet.get(run)
            if r:
                succ = r["success(y/n)"].strip() == "y"
                tape = r["nose_to_target_m"].strip() or "-"
                res = (f"tape: nose {tape} m from the {r['target']} -> {'SUCCESS' if succ else 'FAIL'}", 0.8,
                       GREEN if succ else RED)
                note = r.get("notes", "").strip()
            else:
                res = ("not measured by tape (the dog ended far from the target) -> FAIL", 0.75, RED)
                note = ""
            lines = [(run, 0.9, YELLOW), (f"\"{summ['instruction']}\"", 0.85, WHITE),
                     (f"printed result: {summ['result'][:70]}", 0.6, GREY), res]
            if note:
                lines.append((note[:80], 0.6, GREY))
            w.card(lines)
            src = d / "gui.mp4" if (d / "gui.mp4").exists() else d / "front.mp4"
            w.clip(src, f"Q2 real Go2 - {run}: \"{summ['instruction']}\"")
    w.close()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    q1()
    q2()
