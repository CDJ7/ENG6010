#!/usr/bin/env python3
"""Record a real-dog teleop episode for Q1 at 10 Hz. SENSORS ONLY: this never sends a motion command.

    python real/record_teleop.py --session s1 --episode 3 --goal 3.0 0.5 --notes "goal G3, chair moved"
    python real/record_teleop.py --link sim --seconds 20 --session simtest     # rehearse with the simulator

No SportClient is created (Go2Link(control=False)). You drive the dog with the Unitree handheld controller
while this runs; press any key in this terminal (or Ctrl+C) to stop the episode. Per step (10 Hz) it logs:
  t                   time since start (s, laptop monotonic clock)
  pose                odometry pose [x, y, yaw] (m, m, rad), SportModeState via rt/sportmodestate
  sport_vel_body      SportModeState velocity rotated into the body frame [vx, vy] + yaw_speed [wz]
                      (the "action": what the dog actually did)
  vel_fd              body velocity from finite differences of the pose (what deploy.py feeds the policy)
  lidar36             36-sector scan (m) from rt/utlidar/cloud_deskewed, as in deployment (envs/go2_nav_mujoco.py)
  scan360             the 360-bin scan from Phase 2's cloud_to_scan (NaN = no return)
Output: training_data/real_teleop/raw/<session>_ep<episode>/log.npz + meta.json (goal as tape-measured from the
start pose: forward, left in metres). Convert with real/convert_to_replay.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

Q1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q1))
from envs.go2_nav_mujoco import Go2Observer  # noqa: E402  (also puts the dog repo on sys.path)

import numpy as np  # noqa: E402

RAW = Q1 / "training_data" / "real_teleop" / "raw"


def sport_velocity(link, yaw):
    """SportModeState velocity in the body frame (real dog), or None (simulator link)."""
    st = getattr(link, "state", None)
    if st is None or not hasattr(st, "sport"):
        return None
    s, _, _ = st.sport.get()
    if s is None:
        return None
    if getattr(link, "name", "") == "wifi":
        # Over WebRTC the dog's sportmodestate velocity is already in the body frame (checked 7 Dec 2026 against the
        # odometry finite difference on all 46 Q2 demos: 0-2 deg apart); rotating it by the yaw, as below for the DDS
        # link, turned it by the dog's heading. real/fix_wifi_action_frame.py corrected the logs recorded before this.
        return np.array([float(s.velocity[0]), float(s.velocity[1]), float(s.yaw_speed)])
    vw = np.array(s.velocity[:2], float)                   # odometry frame
    c, si = np.cos(yaw), np.sin(yaw)
    return np.array([c * vw[0] + si * vw[1], -si * vw[0] + c * vw[1], float(s.yaw_speed)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", choices=["go2", "wifi", "sim"], default="go2")
    ap.add_argument("--iface", help="--link go2: Ethernet interface on 192.168.123.x")
    from common.wifi_link import WifiLink, add_wifi_args
    add_wifi_args(ap)
    ap.add_argument("--drive", choices=["remote", "keyboard"], default="remote",
                    help="--link wifi: keyboard = drive from this laptop (W/A/S/D/Q/E, ESC ends the recording)")
    ap.add_argument("--session", required=True, help="lab session id, e.g. s1 (data are split by session)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--goal", nargs=2, type=float, metavar=("FWD", "LEFT"),
                    help="tape-measured goal from the start pose (m forward, m left); omit = trajectory end")
    ap.add_argument("--notes", default="")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until a key)")
    ap.add_argument("--body-height", type=float, default=0.31)
    ap.add_argument("--seed", type=int, default=0, help="only used by --link sim (scene choice)")
    a = ap.parse_args()
    from real_robot.session import Go2Link, RealGo2Session, SimLink, cloud_to_scan
    scene = None
    if a.link == "sim":
        from envs.go2_nav_mujoco import MujocoNavScene, episode_world
        w, start, yaw, goal, _ = episode_world("csi_office", a.seed)
        scene = MujocoNavScene("csi_office", w.prims, start, yaw, goal, link=False)
        link = SimLink(scene.sim)
    else:
        link = (WifiLink(ip=a.ip, aes_key=a.aes_key, control=a.drive == "keyboard", stand=False,
                          keyboard=a.drive == "keyboard") if a.link == "wifi"
                else Go2Link(iface=a.iface, control=False))          # sensors only: nothing here can move the dog
    s = RealGo2Session(link, keys=a.drive != "keyboard", body_height=a.body_height)
    out = RAW / f"{a.session}_ep{a.episode:02d}"
    out.mkdir(parents=True, exist_ok=True)
    ob = Go2Observer(s, goal_xy=(0.0, 0.0))
    log = {k: [] for k in ("t", "pose", "sport_vel_body", "vel_fd", "lidar36", "scan360")}
    kb = a.link == "wifi" and a.drive == "keyboard"
    if kb:
        from common.wifi_link import KEY_HELP, QuietTTY
        print(KEY_HELP, flush=True)
        print(f"Recording {out.name}" + (f": '{a.instruction}'" if hasattr(a, "instruction") else "")
              + ". Drive with the keys; ESC stops the recording.", flush=True)
        tty = QuietTTY().__enter__()
    else:
        tty = None
        print(f"Recording {out.name}. Drive with the Unitree controller; press any key here to stop.", flush=True)
    t0 = s.time
    t_next = time.monotonic()
    sim_drive = np.array([0.25, 0.0, 0.15])                   # --link sim only: the simulator walks a slow arc
    try:
        while not (s.keys and s.keys.pressed.is_set()) \
                and not (kb and link.tele.quit_event.is_set()):
            if a.seconds and s.time - t0 > a.seconds:
                break
            obs, pose, scan = ob.observe(np.zeros(3))
            x, y, yaw = pose
            pts = scan.points_world()
            r360, _, _ = cloud_to_scan(pts, (x, y), yaw, band=(0.12, 0.60)) if len(pts) else \
                (np.full(360, np.nan), 0, 0)
            sv = sport_velocity(link, yaw)
            log["t"].append(s.time - t0)
            log["pose"].append(pose)
            log["sport_vel_body"].append(sv if sv is not None else obs["vel"])
            log["vel_fd"].append(obs["vel"])
            log["lidar36"].append(obs["lidar"])
            log["scan360"].append(r360)
            if len(log["t"]) % 50 == 0:
                print(f"  {len(log['t'])} steps, t = {s.time - t0:.0f} s", flush=True)
            if a.link == "sim":
                scene.sim.cmd_vel(*sim_drive)                 # simulator rehearsal only (no real robot)
                s.step(0.1)
            else:
                t_next += 0.1                                  # fixed 10 Hz schedule
                time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if tty is not None:
            tty.__exit__(None, None, None)
        arr = {k: np.asarray(v, np.float32) for k, v in log.items()}
        np.savez_compressed(out / "log.npz", **arr)
        meta = {"session": a.session, "episode": a.episode, "goal_fwd_left_m": a.goal, "notes": a.notes, "drive": "laptop keyboard" if kb else "Unitree remote",
                "link": a.link, "steps": len(log["t"]), "seconds": round(float(log["t"][-1]) if log["t"] else 0, 1),
                "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), "rate_hz": 10,
                "lidar_topic": "WebRTC LiDAR voxel map (odom frame)" if a.link == "wifi" else "rt/utlidar/cloud_deskewed", "action_source": "SportModeState velocity (body frame)"}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        s.close()
        print(f"{meta['steps']} steps -> {out}")


if __name__ == "__main__":
    main()
