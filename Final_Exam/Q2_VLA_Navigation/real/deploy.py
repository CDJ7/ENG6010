#!/usr/bin/env python3
"""Drive the Go2 to a named object with the fine-tuned SmolVLA, Phase 2's safety layer as the last word.

    # simulator rehearsal (same code path: RealGo2Session over SimLink)
    python real/deploy.py --link sim --ckpt results/train/<run>/checkpoints/last/pretrained_model \
        --instruction "go to the red box" --sim-split test_scene --sim-episode 0
    # REAL DOG (operator present, remote in hand; see real/LAB_CHECKLIST.md). Not run by Claude.
    python real/deploy.py --link go2 --ckpt <...>/pretrained_model --instruction "go to the red box" --device cuda

Loop at 10 Hz: front camera (centre-cropped to 4:3, 320 x 240) + state [odometry velocity, previous command] +
instruction -> SmolVLA chunk of 50 commands, of which --n-action-steps are executed -> clamp to the project
limits (vx -0.1..0.3 m/s, vy +-0.15, wz +-0.5 rad/s) -> SafetyLayer(real_safety_config()) (stops forward motion
at a 0.40 m nose gap) -> RealGo2Session.cmd_vel. Stop-and-think: when a new chunk must be predicted and the
model is slow (CPU: ~3 s), the dog is told to stand still first (on by default; --no-stop-think on a GPU).
The run ends when the policy holds still for 1 s ("arrived"), on --max-seconds, or on an operator stop (any
key in this terminal, the Unitree remote, or a teleop key). Logs: results/deploy/<run>/log.jsonl, summary.json,
front.mp4 (what the policy saw).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
sys.path.insert(0, str(Q2 / "scripts"))
from envs.vla_scene import Recorder  # noqa: E402  (also puts the dog repo on sys.path)

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--link", choices=["go2", "wifi", "sim"], required=True)
    ap.add_argument("--iface", help="--link go2: Ethernet interface on 192.168.123.x")
    from common.wifi_link import WifiLink, add_wifi_args
    add_wifi_args(ap)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--no-stop-think", action="store_true")
    ap.add_argument("--no-safety", action="store_true", help="simulator only")
    ap.add_argument("--sim-split", default="test_scene")
    ap.add_argument("--sim-episode", type=int, default=0)
    ap.add_argument("--run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.link != "sim" and a.no_safety:
        raise SystemExit("--no-safety is for the simulator only")
    import torch
    torch.manual_seed(a.seed)
    from navigation.local import SafetyLayer
    from real_robot.session import Go2Link, OperatorStop, RealGo2Session, real_safety_config
    from vla.policy import SmolVLAController, prep_image
    ctl = SmolVLAController(a.ckpt, a.n_action_steps, device=a.device)
    scene = None
    if a.link == "sim":
        from collect_sim_demos import spec_for
        from envs.vla_scene import VlaScene
        spec = spec_for(a.sim_split, a.sim_episode)
        scene = VlaScene(spec)
        sess = scene.session
    else:
        print("REAL ROBOT: the dog will walk on its own. Clear the area, keep the remote in hand.\n"
              "Press any key in this terminal (or use the remote) to stop it.", flush=True)
        sess = RealGo2Session((WifiLink(ip=a.ip, aes_key=a.aes_key, max_speed=0.30, stand=True) if a.link == "wifi"
                               else Go2Link(iface=a.iface, max_speed=0.30, stand=True)))
    run = a.run or f"{a.link}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = Q2 / "results" / "deploy" / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    safety = None if a.no_safety else SafetyLayer(real_safety_config())
    rec = Recorder(sess)
    flog = open(out / "log.jsonl", "w")
    frames, n, inter, still, reason, prev = [], 0, 0, 0, "time limit", np.zeros(3)
    t0 = sess.time
    ctl.reset()
    try:
        while sess.time - t0 < a.max_seconds:
            img, state, pose = rec.observe()
            state = np.r_[state[:3], prev].astype(np.float32)
            frames.append(prep_image(img))
            need_chunk = len(ctl.policy._queues["action"]) == 0 if getattr(ctl.policy, "_queues", None) else True
            if need_chunk and not a.no_stop_think and n > 0:
                sess.cmd_vel(0.0, 0.0, 0.0)                       # stand still while the model thinks
            tq = time.perf_counter()
            cmd = ctl.act(img, state, a.instruction)
            lat = time.perf_counter() - tq
            sent = cmd.copy()
            if safety is not None:
                safety.observe(sess.lidar())
                sent = np.array(safety.filter(sess.state(), *cmd), float)
            iv = bool(np.abs(sent - cmd).max() > 1e-6)
            inter += iv
            sess.cmd_vel(*sent)
            sess.step(0.1)
            flog.write(json.dumps({"t": round(sess.time - t0, 2), "pose": np.round(pose, 3).tolist(),
                                   "state": np.round(state, 4).tolist(), "cmd": np.round(cmd, 4).tolist(),
                                   "sent": np.round(sent, 4).tolist(), "intervention": iv, "new_chunk": need_chunk,
                                   "latency_s": round(lat, 3)}) + "\n")
            prev = cmd
            n += 1
            still = still + 1 if (abs(cmd[0]) < 0.02 and abs(cmd[1]) < 0.02 and abs(cmd[2]) < 0.05) else 0
            if still >= 10:
                reason = "policy stopped (arrived?)"
                break
            if scene is not None and scene.collided():
                reason = "collision (simulator contact)"
                break
    except OperatorStop as e:
        reason = f"operator stop: {e}"
    finally:
        try:
            sess.stop()
        finally:
            flog.close()
            summary = {"run": run, "link": a.link, "ckpt": a.ckpt, "instruction": a.instruction, "result": reason,
                       "steps": n, "seconds": round(sess.time - t0, 1), "interventions": inter,
                       "intervention_rate": round(inter / max(n, 1), 3), "safety": not a.no_safety, **ctl.latency()}
            if scene is not None:
                summary.update(sim_split=a.sim_split, sim_episode=a.sim_episode, outcome=scene.outcome())
            (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
            print(json.dumps(summary, indent=1, default=float))
            if scene is None:
                sess.close()                # release the dog link first (an open WebRTC link stalls ffmpeg's start)
            if frames:
                from common.video import write_mp4
                write_mp4(frames, out / "front.mp4", fps=10)
            if scene is not None:
                scene.close()


if __name__ == "__main__":
    main()
