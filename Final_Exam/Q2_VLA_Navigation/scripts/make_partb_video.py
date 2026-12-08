"""One video of the Part B real-dog runs: a title card per run (instruction, result, tape measurement, success), then
the run's operator view (results/deploy/<run>/gui.mp4: camera + detections, top-down LiDAR with the VLA's plan and
the commands, every number sent to the dog), sped up --speed times.

    ~/venv_vla/bin/python scripts/make_partb_video.py --tag sim_real_v3_det
Writes results/deploy/partb_<tag>.mp4. Rows come from real/lab_sheet_s1.csv (checkpoint == tag), in run order.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import imageio.v2 as iio
import numpy as np

Q2 = Path(__file__).resolve().parents[1]
W, H = 960, 544


def card(lines, colour=(255, 255, 255)):
    img = np.zeros((H, W, 3), np.uint8)
    y = 150
    for i, (s, scale) in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, s, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour if i else (0, 220, 255), 2, cv2.LINE_AA)
        y += int(70 * scale + 25)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--speed", type=int, default=2)
    ap.add_argument("--card-s", type=float, default=3.0)
    a = ap.parse_args()
    rows = sorted((r for r in csv.DictReader(open(Q2 / "real" / "lab_sheet_s1.csv")) if r["checkpoint"] == a.tag),
                  key=lambda r: r["run"])
    fps = 10 * a.speed
    out = Q2 / "results" / "deploy" / f"partb_{a.tag}.mp4"
    wr = iio.get_writer(str(out), fps=fps, codec="libx264", quality=7, macro_block_size=8)
    ok = sum(r["success(y/n)"].strip().lower() == "y" for r in rows)
    for _ in range(int(a.card_s * fps)):
        wr.append_data(card([("Q2: SmolVLA + YOLO-World on the real Unitree Go2", 0.9),
                             (f"{len(rows)} runs, {ok} successes (nose within 0.75 m of the target, by tape)", 0.7),
                             (f"model {a.tag}, video {a.speed}x speed", 0.6)]))
    for r in rows:
        g = Q2 / "results" / "deploy" / r["run"] / "gui.mp4"
        succ = r["success(y/n)"].strip().lower() == "y"
        lines = [(r["run"], 0.9), (f"\"{r['instruction']}\"  ({r['phrasing(train/test)']} phrasing)", 0.75),
                 (f"printed result: {r['result_printed'][:60]}", 0.55),
                 (f"tape: nose {r['nose_to_target_m']} m from the {r['target']}  ->  {'SUCCESS' if succ else 'FAIL'}", 0.7)]
        for _ in range(int(a.card_s * fps)):
            wr.append_data(card(lines))
        if not g.exists():
            print("no gui.mp4 for", r["run"])
            continue
        tag = f"{r['run']}  \"{r['instruction']}\"  {a.speed}x"
        for f in iio.get_reader(str(g)):
            f = np.ascontiguousarray(cv2.resize(np.asarray(f), (W, H)))
            cv2.rectangle(f, (0, H - 26), (W, H), (0, 0, 0), -1)
            cv2.putText(f, tag, (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)
            wr.append_data(f)
        print("added", r["run"], "success" if succ else "fail")
    wr.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
