"""Open-loop "dream" video: the world model's imagined LiDAR next to the real LiDAR for the same actions.

    python scripts/dream_video.py --ckpt results/runs/main_s0/final.pt --episode 0 --start 20 --horizon 50
    python scripts/dream_video.py --ckpt ... --file training_data/real_teleop/s1_ep01.npz --name q1_dream_real

The model filters `--context` real steps, then rolls its prior forward through the recorded actions without
seeing any more observations. Each frame: the real 36-sector scan (left), the decoded imagined scan (middle),
both overlaid in the robot frame (right), with the per-step LiDAR error. Writes media/<name>.mp4/.gif/.json.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import Q1, cap_threads, seed_all, write_json  # noqa: E402

cap_threads()
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common.video import put_text, write_gif, write_mp4  # noqa: E402
from dreamer.replay import load_episode  # noqa: E402
from scripts.openloop import TESTSET, dream, load_agent  # noqa: E402

D_MAX = 3.0


def polar(ranges, size=320, color=(30, 90, 220), title="", base=None, goal=None):
    img = np.full((size, size, 3), 250, np.uint8) if base is None else base
    c = size // 2
    k = (size / 2 - 12) / D_MAX
    if base is None:
        for r in (1, 2, 3):
            cv2.circle(img, (c, c), int(r * k), (215, 215, 215), 1)
        cv2.rectangle(img, (c - int(0.16 * k), c - int(0.35 * k)), (c + int(0.16 * k), c + int(0.35 * k)),
                      (220, 60, 60), -1)
    n = len(ranges)
    pts = []
    for i, r in enumerate(ranges):
        a = i * 2 * np.pi / n
        x, y = r * np.cos(a), r * np.sin(a)                     # robot frame: x ahead (up), y left
        pts.append((int(c - y * k), int(c - x * k)))
    cv2.polylines(img, [np.array(pts, np.int32)], True, color, 2)
    for p in pts:
        cv2.circle(img, p, 2, color, -1)
    if goal is not None:
        rho, th = goal
        rho = min(rho, D_MAX)
        cv2.drawMarker(img, (int(c - rho * np.sin(th) * k), int(c - rho * np.cos(th) * k)), (40, 170, 60),
                       cv2.MARKER_CROSS, 14, 2)
    if title:
        put_text(img, [title], (6, 18), 0.45)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--file", help="episode .npz (default: the open-loop test set episode --episode)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--context", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--name", default="q1_dream_vs_real_sim")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_all(a.seed)
    f = a.file or sorted(glob.glob(str(TESTSET / "ep_*.npz")))[a.episode]
    ep = load_episode(f)
    agent = load_agent(a.ckpt)
    T = len(ep["reward"])
    h = min(a.horizon, T - a.start - a.context)
    pred, true, rp, rt = dream(agent, ep, a.start, a.context, h)
    frames, errs = [], []
    for t in range(h):
        e = float(np.abs(pred[t, :36] - true[t, :36]).mean())
        errs.append(e)
        g_true = (true[t, 36], np.arctan2(true[t, 37], true[t, 38]))
        g_pred = (pred[t, 36], np.arctan2(pred[t, 37], pred[t, 38]))
        left = polar(true[t, :36], title="real LiDAR", goal=g_true)
        mid = polar(np.clip(pred[t, :36], 0, D_MAX), color=(230, 120, 0), title="imagined (prior only)", goal=g_pred)
        both = polar(true[t, :36], title="overlay")
        both = polar(np.clip(pred[t, :36], 0, D_MAX), color=(230, 120, 0), base=both)
        frame = np.hstack([left, mid, both])
        put_text(frame, [f"open-loop step {t + 1}/{h} ({(t + 1) * 0.1:.1f} s after the last real observation)",
                         f"LiDAR mean abs error {e:.2f} m   reward real {rt[t]:+.3f} imagined {rp[t]:+.3f}"],
                 (8, 280), 0.42)
        frames.append(frame)
    out = Q1 / "media"
    write_mp4(frames, out / f"{a.name}.mp4", fps=5)
    write_gif(frames, out / f"{a.name}.gif", fps=5, every=1, width=720)
    write_json(out / f"{a.name}.json", {"file": str(f), "ckpt": a.ckpt, "start": a.start, "context": a.context,
                                        "horizon": h, "lidar_mae_per_step": [round(x, 4) for x in errs]})
    import imageio.v2 as imageio                                  # stills for the report: steps 1, 10, last
    picks = sorted({0, min(9, h - 1), h - 1})
    (Q1 / "results" / "plots").mkdir(parents=True, exist_ok=True)
    imageio.imwrite(Q1 / "results" / "plots" / f"{a.name}_frames.png", np.vstack([frames[k] for k in picks]))
    print(a.name, "LiDAR MAE first/last:", round(errs[0], 3), round(errs[-1], 3))


if __name__ == "__main__":
    main()
