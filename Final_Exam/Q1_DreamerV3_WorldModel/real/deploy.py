#!/usr/bin/env python3
"""Drive the Go2 to a goal with the trained DreamerV3 actor, Phase 2's safety layer as the last word.

    # test in the simulator (the real dog's code path, SimLink; safe to run anywhere):
    python real/deploy.py --link sim --ckpt results/runs/main_s0/final.pt --sim-episode 3
    # REAL DOG (the user runs this, never Claude): goal tape-measured from the start pose
    python real/deploy.py --link go2 --ckpt results/runs/main_s0/final.pt --goal 3.0 0.5 --run G1_try1

Loop at 10 Hz: Go2Observer builds x_t (36-sector LiDAR from rt/utlidar/cloud_deskewed, goal [rho, theta] from
odometry, finite-difference velocity, a_{t-1}) -> the actor's mode a_t -> the Q1 action scaling (vx 0..0.3 m/s,
vy +-0.15, wz +-0.5 rad/s) -> SafetyLayer(real_safety_config()) (stops forward motion at a 0.40 m nose gap,
slows from 0.90 m, blocks turns that would sweep into something) -> RealGo2Session.cmd_vel.
Stops: arrival within 0.35 m, --max-seconds, any key in the terminal (TerminalKeys), the Unitree remote taking
over, stale odometry / LiDAR. Every step is logged to results/deploy/<run>/log.jsonl (observation summary, actor
action, command, command after the safety layer, intervention flag, pose) and summary.json at the end; the front
camera goes to front.mp4 with the step's numbers on each frame (--no-video to skip).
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

from envs.go2_nav_2d import action_to_cmd  # noqa: E402


FLIP = np.array([1.0, -1.0, -1.0], np.float32)          # action / velocity: vx kept, vy and wz change sign
MIRROR_IDX = (-np.arange(36)) % 36                       # LiDAR sector k (angle 10k deg) <-> sector -k


def mirror_obs(o):
    return {"lidar": np.asarray(o["lidar"])[MIRROR_IDX], "goal": np.array([o["goal"][0], -o["goal"][1]], np.float32),
            "vel": (np.asarray(o["vel"]) * FLIP).astype(np.float32),
            "prev_action": (np.asarray(o["prev_action"]) * FLIP).astype(np.float32)}


class MirrorPolicy:
    """The trained actor made exactly left-right symmetric: one copy sees the world, a second (own recurrent state)
    sees its mirror image (LiDAR sectors swapped, goal angle, vy, wz and previous action negated); the second
    action is mirrored back and the two are averaged. Found on the real dog (6 Dec): the raw actor leans right
    (vy < 0 on 65-97 % of steps, also on mirrored real inputs offline), so it only ever side-stepped right and
    got stuck when the right was blocked. Averaging with the mirror cancels any built-in side preference; the
    side it chooses then comes from the scene. Both copies are fed the executed (averaged) action."""

    def __init__(self, agent):
        from scripts.rollout import AgentPolicy
        self.a, self.b = AgentPolicy(agent, explore=False), AgentPolicy(agent, explore=False)

    def __call__(self, obs, first):
        a1 = self.a(obs, first)
        a2 = self.b(mirror_obs(obs), first) * FLIP
        act = ((a1 + a2) / 2).astype(np.float32)
        self.a.prev, self.b.prev = act[None].copy(), (act * FLIP)[None].astype(np.float32)
        return act


def annotate(rgb, t, obs, sent, iv, width=480):
    """Front-camera frame scaled to `width`, with time, goal distance/bearing, the sent command and SAFETY on it."""
    import cv2
    h, w = rgb.shape[:2]
    img = cv2.resize(rgb, (width, int(h * width / w)))
    lines = [f"t {t:4.1f} s  goal {obs['goal'][0]:.2f} m  {np.degrees(obs['goal'][1]):+4.0f} deg",
             f"vx {sent[0]:+.2f}  vy {sent[1]:+.2f}  wz {sent[2]:+.2f}" + ("  SAFETY" if iv else "")]
    for i, txt in enumerate(lines):
        y = 20 + 20 * i
        cv2.putText(img, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 80) if iv and i else (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", choices=["go2", "wifi", "sim"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--goal", nargs=2, type=float, metavar=("FWD", "LEFT"), help="goal from the start pose (m)")
    ap.add_argument("--run", default=None, help="name of this run (log folder)")
    ap.add_argument("--iface", help="--link go2: Ethernet interface on 192.168.123.x")
    from common.wifi_link import WifiLink, add_wifi_args
    add_wifi_args(ap)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--arrive", type=float, default=0.35)
    ap.add_argument("--no-safety", action="store_true", help="simulator only: refuse with --link go2")
    ap.add_argument("--sim-env", default="csi_office")
    ap.add_argument("--sim-episode", type=int, default=0)
    ap.add_argument("--body-height", type=float, default=0.31)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true", help="do not save the front camera (results/deploy/<run>/front.mp4)")
    ap.add_argument("--no-symmetric", action="store_true",
                    help="use the raw policy (default: average it with its left-right mirror image, see MirrorPolicy)")
    a = ap.parse_args()
    if a.link != "sim" and a.no_safety:
        raise SystemExit("--no-safety is for the simulator only")
    if a.link != "sim" and a.goal is None:
        raise SystemExit("--goal FWD LEFT is required on the real dog")
    import torch
    torch.manual_seed(a.seed)
    from dreamer.agent import Agent, AgentConfig
    from navigation.local import SafetyLayer
    from real_robot.session import Go2Link, OperatorStop, RealGo2Session, real_safety_config
    from scripts.rollout import AgentPolicy
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    agent = Agent(AgentConfig(**ck["cfg"]))
    agent.load_state_dict(ck["state"])
    agent.eval()
    pol = AgentPolicy(agent, explore=False) if a.no_symmetric else MirrorPolicy(agent)

    scene = None
    if a.link == "sim":
        from envs.go2_nav_mujoco import MujocoNavScene, episode_world
        w, start, yaw, goal_w, _ = episode_world(a.sim_env, a.sim_episode)
        scene = MujocoNavScene(a.sim_env, w.prims, start, yaw, goal_w)
        sess = scene.session
    else:
        print("REAL ROBOT: the dog will walk on its own. Clear the area, keep the remote in hand.\n"
              "Press any key in this terminal (or use the remote) to stop it.", flush=True)
        sess = RealGo2Session((WifiLink(ip=a.ip, aes_key=a.aes_key, max_speed=0.30, stand=True) if a.link == "wifi"
                               else Go2Link(iface=a.iface, max_speed=0.30, stand=True)), body_height=a.body_height)
    st = sess.state()
    p0 = np.array([st.position[0], st.position[1], st.yaw])
    if a.goal is not None:
        f, l = a.goal
        goal = p0[:2] + [f * np.cos(p0[2]) - l * np.sin(p0[2]), f * np.sin(p0[2]) + l * np.cos(p0[2])]
    else:
        goal = np.asarray(goal_w, float)
    run = a.run or f"{a.link}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = Q1 / "results" / "deploy" / run
    out.mkdir(parents=True, exist_ok=True)
    safety = None if a.no_safety else SafetyLayer(real_safety_config())
    ob = Go2Observer(sess, goal)
    prev = np.zeros(3, np.float32)
    flog = open(out / "log.jsonl", "w")
    n, inter, reason, path = 0, 0, "time limit", 0.0
    frames = []                     # the dog's front camera, one frame per step, with the step's numbers on it
    t0 = sess.time
    obs, pose, scan = ob.observe(prev)
    try:
        while sess.time - t0 < a.max_seconds:
            if obs["goal"][0] <= a.arrive:
                reason = "arrived"
                break
            act = pol(obs, n == 0)
            cmd = action_to_cmd(act)
            sent = cmd.copy()
            if safety is not None:
                safety.observe(scan)
                sent = np.array(safety.filter(sess.state(), *cmd), float)
            iv = bool(np.abs(sent - cmd).max() > 1e-6)
            inter += iv
            if not a.no_video:
                cam = sess.camera()
                if cam is not None:
                    frames.append(annotate(cam.rgb, sess.time - t0, obs, sent, iv))
            sess.cmd_vel(*sent)
            sess.step(0.1)
            flog.write(json.dumps({"t": round(sess.time - t0, 2), "pose": np.round(pose, 3).tolist(),
                                   "goal_rho_theta": np.round(obs["goal"], 3).tolist(),
                                   "lidar_min": round(float(obs["lidar"].min()), 3),
                                   "lidar_front": round(float(min(obs["lidar"][[0, 1, 35]])), 3),
                                   "action": np.round(act, 4).tolist(), "cmd": np.round(cmd, 4).tolist(),
                                   "sent": np.round(sent, 4).tolist(), "intervention": iv}) + "\n")
            prev = act
            npose = pose
            obs, pose, scan = ob.observe(prev)
            path += float(np.hypot(*(pose[:2] - npose[:2])))
            n += 1
            if scene is not None:
                from envs.go2_nav_mujoco import collided
                if collided(scene.sim):
                    reason = "collision (simulator contact)"
                    break
    except OperatorStop as e:
        reason = f"operator stop: {e}"
    finally:
        try:
            sess.stop()
        finally:
            flog.close()
            summary = {"run": run, "link": a.link, "ckpt": a.ckpt, "policy": "raw" if a.no_symmetric else "mirror-symmetric", "goal_odom": np.round(goal, 3).tolist(),
                       "goal_fwd_left_m": a.goal, "result": reason, "steps": n,
                       "seconds": round(sess.time - t0, 1), "path_m": round(path, 3),
                       "final_dist_m": round(float(obs["goal"][0]), 3), "interventions": inter,
                       "intervention_rate": round(inter / max(n, 1), 3), "safety": not a.no_safety,
                       "sim_env": a.sim_env if a.link == "sim" else None,
                       "sim_episode": a.sim_episode if a.link == "sim" else None}
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
            print(json.dumps(summary, indent=1))
            if scene is not None:
                scene.close()
            else:
                sess.close()            # release the dog link first (an open WebRTC link stalls ffmpeg's start)
            if frames:
                from common.video import write_mp4
                write_mp4(frames, out / "front.mp4", fps=10)
                print(f"front camera: {out / 'front.mp4'} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
