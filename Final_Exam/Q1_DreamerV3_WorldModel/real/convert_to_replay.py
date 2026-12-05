#!/usr/bin/env python3
"""Convert real/record_teleop.py logs into Q1 replay episodes (same .npz schema as sim_replay).

    python real/convert_to_replay.py                          # every raw/<session>_epXX that has no episode yet
    python real/convert_to_replay.py --raw training_data/real_teleop/raw/s1_ep03 --force

Per log:
  * goal: the tape-measured goal (meta.json goal_fwd_left_m, metres forward / left of the start pose), else the
    trajectory's last pose; converted into the odometry frame with the start pose;
  * observations: lidar = lidar36, goal = [rho, theta] recomputed from the pose, vel = vel_fd (the finite-difference
    velocity deploy.py uses), prev_action = the previous action;
  * action a_{t-1} (the command that led into step t) = cmd_to_action(SportModeState body velocity at t): what
    the dog actually did, mapped back into [-1, 1] with the Q1 action scaling (clipped: the teleop may exceed it);
  * reward computed after the fact with the twin's terms: 1.0 x progress in Euclidean distance to the goal (no
    map, so not geodesic), -0.005 per step, +10 and is_terminal on arrival within 0.35 m, -10 and is_terminal at a
    step marked in meta.json "collision_t" (seconds; the operator notes contacts, nothing senses them);
  * is_first on step 0, is_last on the final step.
Writes training_data/real_teleop/<name>.npz and updates training_data/real_teleop/summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

Q1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q1))

import numpy as np  # noqa: E402

from envs.go2_nav_2d import cmd_to_action  # noqa: E402
from dreamer.replay import save_episode  # noqa: E402

REAL = Q1 / "training_data" / "real_teleop"
ARRIVE, R_TIME, R_ARRIVE, R_COLL = 0.35, -0.005, 10.0, -10.0


def goal_in_odom(start_pose, fwd_left):
    x, y, yaw = start_pose
    f, l = fwd_left
    return np.array([x + f * np.cos(yaw) - l * np.sin(yaw), y + f * np.sin(yaw) + l * np.cos(yaw)])


def convert(log: dict, meta: dict) -> dict:
    pose = np.asarray(log["pose"], float)
    T = len(pose)
    goal = goal_in_odom(pose[0], meta["goal_fwd_left_m"]) if meta.get("goal_fwd_left_m") else pose[-1, :2]
    rel = goal[None] - pose[:, :2]
    rho = np.hypot(rel[:, 0], rel[:, 1])
    th = (np.arctan2(rel[:, 1], rel[:, 0]) - pose[:, 2] + np.pi) % (2 * np.pi) - np.pi
    act_now = cmd_to_action(np.asarray(log["sport_vel_body"], float)).astype(np.float32)
    action = np.zeros((T, 3), np.float32)
    action[1:] = act_now[1:]                         # a_{t-1}: the motion between t-1 and t, measured at t
    prev_action = np.zeros((T, 3), np.float32)
    prev_action[1:] = action[1:]                     # the observation's prev_action is that same a_{t-1}
    reward = np.zeros(T, np.float32)
    term = np.zeros(T, bool)
    reward[1:] = 1.0 * (rho[:-1] - rho[1:]) + R_TIME
    end = T
    hit = np.flatnonzero(rho <= ARRIVE)
    coll_t = meta.get("collision_t")
    k_coll = int(np.searchsorted(np.asarray(log["t"]), coll_t)) if coll_t is not None else None
    if len(hit) and (k_coll is None or hit[0] < k_coll):
        end = int(hit[0]) + 1
        reward[end - 1] += R_ARRIVE
        term[end - 1] = True
    elif k_coll is not None and k_coll < T:
        end = k_coll + 1
        reward[end - 1] += R_COLL
        term[end - 1] = True
    first = np.zeros(T, bool)
    first[0] = True
    last = np.zeros(T, bool)
    last[end - 1] = True
    sl = slice(0, end)
    return {"lidar": np.asarray(log["lidar36"], np.float32)[sl],
            "goal": np.stack([rho, th], -1).astype(np.float32)[sl],
            "vel": np.asarray(log["vel_fd"], np.float32)[sl], "prev_action": prev_action[sl],
            "action": action[sl], "reward": reward[sl], "is_first": first[sl], "is_last": last[sl],
            "is_terminal": term[sl], "pose": pose.astype(np.float32)[sl], "t": np.asarray(log["t"], np.float32)[sl],
            "goal_odom": goal.astype(np.float32), "meta_source": np.asarray("real_teleop"),
            "meta_session": np.asarray(meta["session"]), "meta_link": np.asarray(meta.get("link", "go2"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="*", help="raw folders (default: all under training_data/real_teleop/raw)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--include-sim", action="store_true", help="also convert --link sim rehearsals")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    a = ap.parse_args()
    raws = [Path(r) for r in a.raw] if a.raw else sorted(p for p in (REAL / "raw").glob("*") if p.is_dir())
    for r in raws:
        meta = json.loads((r / "meta.json").read_text())
        if meta.get("link") == "sim" and not a.include_sim:
            print(f"skip {r.name} (simulator rehearsal; --include-sim to convert)")
            continue
        out = REAL / f"{r.name}.npz"
        if out.exists() and not a.force:
            continue
        z = np.load(r / "log.npz")
        ep = convert({k: z[k] for k in z.files}, meta)
        save_episode(out, ep)
        print(f"{r.name}: {len(ep['reward'])} steps, return {ep['reward'].sum():.2f}, "
              f"terminal {bool(ep['is_terminal'].any())}")
    eps = sorted(REAL.glob("*.npz"))
    rows = []
    for f in eps:
        z = np.load(f)
        rows.append({"file": f.name, "session": str(z["meta_session"]), "steps": int(len(z["reward"])),
                     "return": float(z["reward"].sum()), "arrived": bool(z["is_terminal"].any() and z["reward"][-1] > 5),
                     "collision": bool(z["is_terminal"].any() and z["reward"][-1] < -5)})
    summary = {"episodes": len(rows), "steps": sum(r["steps"] for r in rows),
               "minutes": round(sum(r["steps"] for r in rows) / 600, 2),
               "sessions": sorted({r["session"] for r in rows}), "rows": rows}
    (REAL / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['episodes']} real episodes, {summary['steps']} steps")


if __name__ == "__main__":
    main()
