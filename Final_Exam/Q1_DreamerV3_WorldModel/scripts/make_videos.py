"""Q1 videos: MuJoCo Go2 missions (follow camera + top-down map with LiDAR and goal), training progress.

    python scripts/make_videos.py mission --policy dreamer --ckpt results/runs/main_s0/final.pt --env csi_office --episode 3
    python scripts/make_videos.py mission --policy planner --env csi_office --episode 3
    python scripts/make_videos.py progress --run results/runs/main_s0 --episodes 3   # early vs final, 2-D twin

Writes media/<name>.mp4 (H.264) and a GIF next to it. A mission frame: left the chase camera behind the dog
(MuJoCo render), right the top-down map (held-out building + added obstacles), the path so far, the 36 LiDAR
sectors the policy sees, the goal; the overlay gives the goal distance / bearing and the command sent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import Q1, cap_threads, seed_all, write_json  # noqa: E402

cap_threads()
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common.video import FrameStore, put_text, write_gif, write_mp4  # noqa: E402

MEDIA = Q1 / "media"


def topdown(world, traj, pose, lidar, goal, size=480, title=None, lidar_color=(255, 140, 0)):
    """RGB top-down image of a World with path, LiDAR sectors and goal."""
    H, W = world.blocked.shape
    k = size / max(H, W)
    img = np.full((H, W, 3), 245, np.uint8)
    img[world.blocked] = (60, 60, 70)
    img = cv2.resize(img, (int(W * k), int(H * k)), interpolation=cv2.INTER_NEAREST)
    img = np.ascontiguousarray(img[::-1])                     # y up

    def px(xy):
        c = (np.asarray(xy, float) - world.origin) / world.res * k
        return int(c[0]), int(img.shape[0] - 1 - c[1])

    g = px(goal)
    cv2.circle(img, g, max(3, int(0.35 / world.res * k)), (40, 190, 60), 2)
    cv2.drawMarker(img, g, (40, 190, 60), cv2.MARKER_CROSS, 12, 2)
    if len(traj) > 1:
        pts = np.array([px(p[:2]) for p in traj], np.int32)
        cv2.polylines(img, [pts], False, (30, 90, 220), 2)
    if pose is not None:
        x, y, yaw = pose
        if lidar is not None:
            for i, r in enumerate(lidar):
                a = yaw + i * 2 * np.pi / len(lidar)
                e = (x + r * np.cos(a), y + r * np.sin(a))
                cv2.line(img, px((x, y)), px(e), lidar_color, 1)
        L, Wd = 0.70, 0.32
        c, s = np.cos(yaw), np.sin(yaw)
        corners = [(x + c * u - s * v, y + s * u + c * v) for u, v in
                   ((L / 2, Wd / 2), (L / 2, -Wd / 2), (-L / 2, -Wd / 2), (-L / 2, Wd / 2))]
        cv2.fillPoly(img, [np.array([px(p) for p in corners], np.int32)], (220, 60, 60))
        cv2.line(img, px((x, y)), px((x + 0.45 * c, y + 0.45 * s)), (255, 255, 255), 2)
    if title:
        put_text(img, [title], (6, 18), 0.45)
    return img


def fit(img, h):
    return cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))


def mission(a):
    from envs.go2_nav_mujoco import MujocoNavScene, episode_world, run_mujoco_episode
    import torch
    from scripts.evaluate import episode_seed
    from scripts.evaluate import hard_or_normal
    world, start, yaw, goal, shortest = hard_or_normal(a.env, a.episode, a.hard)
    scene = MujocoNavScene(a.env, world.prims, start, yaw, goal)
    frames, traj = FrameStore(), []
    label = {"dreamer": "DreamerV3 actor", "planner": "Phase 2 planner + safety", "random": "random actions"}[a.policy]
    if a.safety:
        label += " + safety layer"

    def cb(t, obs, pose, cmd, sent):
        traj.append(pose)
        cam = scene.sim.render_view(640, 480, distance=2.2, elevation=-30)
        lid = obs["lidar"] if obs is not None else None
        td = topdown(world, traj, pose, lid, goal, 480, f"{a.env} (held out)")
        lines = [label, f"t = {t * 0.1:4.1f} s"]
        if obs is not None:
            lines.append(f"goal {obs['goal'][0]:.2f} m, {np.degrees(obs['goal'][1]):+.0f} deg")
        if cmd is not None:
            lines.append(f"cmd vx {cmd[0]:.2f} vy {cmd[1]:+.2f} wz {cmd[2]:+.2f}")
            if sent is not None and np.abs(np.asarray(sent) - np.asarray(cmd)).max() > 1e-6:
                lines.append("SAFETY LAYER ACTIVE")
        put_text(cam, lines)
        frames.append(np.hstack([cam, fit(td, 480)]))

    try:
        if a.policy == "planner":
            from scripts.evaluate import run_planner
            res, _ = run_planner(scene, a.max_steps, frame_cb=lambda t, o, p, c, s: cb(t, None, p, c, None))
        else:
            safety = None
            if a.safety:
                from navigation.local import SafetyLayer
                from real_robot.session import real_safety_config
                safety = SafetyLayer(real_safety_config())
            if a.policy == "random":
                rng = np.random.default_rng(episode_seed(a.seed, a.env, a.episode))
                act = lambda o, f: rng.uniform(-1, 1, 3)
            else:
                from scripts.evaluate import load_actor
                from scripts.rollout import AgentPolicy
                act = AgentPolicy(load_actor(a.ckpt), explore=False)
            # seed AFTER building the actor (its initialisation draws random numbers), exactly as scripts/evaluate.py
            # does, so the posterior samples - and therefore the episode - are the evaluated ones
            torch.manual_seed(episode_seed(a.seed, a.env, a.episode))
            res, _ = run_mujoco_episode(scene, act, a.max_steps, safety=safety, frame_cb=cb)
    finally:
        scene.close()
    outcome = "SUCCESS" if res["success"] else ("COLLISION" if res["collision"] else "TIME LIMIT")
    for _ in range(15):
        f = frames[-1].copy()
        put_text(f, [f"{outcome}: {res['time_s']} s, path {res['path_m']} m"], (8, 460), 0.7, (255, 255, 0))
        frames.append(f)
    name = a.name or f"q1_mission_{a.policy}{'_safety' if a.safety else ''}_{a.env}{'_hard' if a.hard else ''}_ep{a.episode}"
    write_mp4(frames, MEDIA / f"{name}.mp4")
    write_gif(frames, MEDIA / f"{name}.gif", every=3, width=560)
    write_json(MEDIA / f"{name}.json", {"result": res, "env": a.env, "episode": a.episode, "policy": a.policy,
                                        "ckpt": a.ckpt, "safety": a.safety})
    print(name, res)


def list_store(it):
    st = FrameStore()
    for f in it:
        st.append(f)
    return st


def progress(a):
    """Early vs final checkpoints of one run in the same 2-D twin episodes, side by side."""
    import torch
    from dreamer.agent import Agent, AgentConfig
    from envs.go2_nav_2d import Go2Nav2D, NavConfig
    from scripts.rollout import AgentPolicy, EVAL2D_SEED
    run = Path(a.run)
    snaps = sorted((run / "ckpt_full").glob("snap_*.pt"))
    picks = [snaps[1], snaps[len(snaps) // 2], snaps[-1]] if len(snaps) >= 3 else snaps
    agents = []
    for f in picks:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        ag = Agent(AgentConfig(**ck["cfg"]))
        ag.load_state_dict(ck["state"])
        agents.append((ck["env_steps"], ag))
    frames = FrameStore()
    results = []
    for e in range(a.episodes):
        seed = EVAL2D_SEED + a.first + e
        rolls = []
        for steps, ag in agents:
            env = Go2Nav2D(NavConfig(randomize=False))
            pol = AgentPolicy(ag)
            obs, _ = env.reset(seed=seed)
            seq = [(env.xy.copy(), env.yaw, obs["lidar"])]
            done, info = False, {}
            first = True
            while not done:
                obs, r, te, tr, info = env.step(pol(obs, first))
                first = False
                seq.append((env.xy.copy(), env.yaw, obs["lidar"]))
                done = te or tr
            out = "success" if info["arrived"] else ("collision" if info["collided"] else "time limit")
            rolls.append((steps, env.world, env.goal, seq, out))
            results.append({"seed": seed, "env_steps": steps, "outcome": out, "steps": info["t"]})
        T = max(len(r[3]) for r in rolls)
        for t in range(0, T, 2):
            panels = []
            for steps, world, goal, seq, out in rolls:
                k = min(t, len(seq) - 1)
                traj = [(*p[0], p[1]) for p in seq[:k + 1]]
                p = seq[k]
                img = topdown(world, traj, (*p[0], p[1]), p[2], goal, 360,
                              f"after {steps // 1000}k env steps" + (f": {out}" if k == len(seq) - 1 else ""))
                panels.append(fit(img, 360))
            frames.append(np.hstack(panels))
    name = a.name or f"q1_training_progress_{run.name}"
    w = max(frames[k].shape[1] for k in range(len(frames)))
    frames = (np.pad(f, ((0, 0), (0, w - f.shape[1]), (0, 0)), constant_values=255) for f in frames)
    frames = list_store(frames)
    write_mp4(frames, MEDIA / f"{name}.mp4", fps=15)
    write_gif(frames, MEDIA / f"{name}.gif", fps=15, every=2, width=720)
    write_json(MEDIA / f"{name}.json", {"run": str(run), "checkpoints": [str(p.name) for p in picks],
                                        "episodes": results})
    print(name, results)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mission")
    m.add_argument("--policy", choices=["dreamer", "planner", "random"], required=True)
    m.add_argument("--ckpt")
    m.add_argument("--safety", action="store_true")
    m.add_argument("--env", default="csi_office")
    m.add_argument("--episode", type=int, default=0)
    m.add_argument("--max-steps", type=int, default=600)
    m.add_argument("--hard", action="store_true", help="episode from the harder set (scripts/evaluate.py --hard)")
    m.add_argument("--name")
    m.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("progress")
    p.add_argument("--run", required=True)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--name")
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_all(a.seed)
    mission(a) if a.cmd == "mission" else progress(a)


if __name__ == "__main__":
    main()
