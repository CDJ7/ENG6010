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
front.mp4 (what the policy saw), gui.mp4 (the operator view).

Detector-guided mode (--detector guide, the default on the real dog): YOLO-World (vla/target_detector.py, from the
dog repo's Phase 2) looks for the instructed --target among --objects in the full camera image every step. While
the target is seen (or was seen < 3 s ago: the last fix is followed by odometry), its bearing steers the dog (wz = 1.2 x bearing, clamped) and the VLA's
forward speed is used (at least the speed floor; 0 while |bearing| > 25 deg, turning first); the run ends
"arrived" when the LiDAR range along the bearing puts the nose within --arrive-m of it. When the target is not
seen the VLA drives; if the LiDAR says close but the target box is small and wholly inside the image, the run
ends "blocked" (something else is in the way); when it has not been seen for --search-after s the dog turns in place to look for it (towards
where it was last seen); after one full turn without seeing it the run ends "target not found". --detector show: boxes in the GUI only, the VLA drives alone. --detector off: no
detector. The safety layer filters every command in every mode. --gui (default when a display is available)
shows the operator view; its keys: SPACE/ESC stop, W/S/A/D/Q/E take over (deploy_gui.py).
On --link wifi the dog's built-in obstacle avoidance is switched off for the run and restored afterwards
(--keep-avoidance to leave it on).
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

CAM_H = 0.36      # m, Go2 front camera above the floor when standing (body 0.31 + 0.05)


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
    ap.add_argument("--vx-floor", type=float, default=None,
                    help="real dog: forward commands above --vx-stop are mapped linearly from [vx-stop, 0.30] to [vx-floor, 0.30] "
                         "(the Go2 barely walks below ~0.16 m/s; default 0.20 on the dog, off in the simulator)")
    ap.add_argument("--vx-stop", type=float, default=0.04)
    ap.add_argument("--ceiling", type=float, default=0.50,
                    help="--link wifi: LiDAR points higher than this above the floor are ignored (the Go2 is ~0.40 m tall; person-height ghosts left in the dog's map at 0.53-0.58 m blocked runs 01-02 of 7 Dec)")
    ap.add_argument("--detector", choices=["guide", "show", "off"], default=None,
                    help="default: guide on the real dog, off in the simulator")
    ap.add_argument("--target", help="the instructed object's name, e.g. 'red box' (for the detector)")
    ap.add_argument("--objects", nargs="*", default=[], help="all object names in the room (detector classes)")
    ap.add_argument("--arrive-m", type=float, default=0.70, help="detector mode: nose-to-target distance that ends the run")
    ap.add_argument("--search-after", type=float, default=4.0)
    ap.add_argument("--gui", choices=["on", "off", "auto"], default="auto")
    ap.add_argument("--keep-avoidance", action="store_true", help="--link wifi: leave the dog's built-in avoidance on")
    ap.add_argument("--dry-run", action="store_true",
                    help="--link wifi: view-only link (no stand-up, no motion mode, no teleop: no Move command can reach "
                         "the dog); everything else runs live (camera, detector, LiDAR, VLA, window). For checking.")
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
        if a.dry_run and a.link != "wifi":
            raise SystemExit("--dry-run is for --link wifi")
        if a.dry_run:
            print("DRY RUN: view-only link, the dog will not move.", flush=True)
        else:
            print("REAL ROBOT: the dog will walk on its own. Clear the area, keep the remote in hand.\n"
                  "Press any key in this terminal (or use the remote) to stop it.", flush=True)
        sess = RealGo2Session((WifiLink(ip=a.ip, aes_key=a.aes_key, max_speed=0.30, stand=not a.dry_run, control=not a.dry_run,
                                         ceiling=a.ceiling, avoidance_off=not (a.keep_avoidance or a.dry_run)) if a.link == "wifi"
                               else Go2Link(iface=a.iface, max_speed=0.30, stand=True)))
    run = a.run or f"{a.link}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = Q2 / "results" / "deploy" / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    safety = None if a.no_safety else SafetyLayer(real_safety_config())
    rec = Recorder(sess)
    vx_floor = (a.vx_floor if a.vx_floor is not None else (0.0 if a.link == "sim" else 0.20))
    mode_det = a.detector or ("off" if a.link == "sim" else "guide")
    det = None
    if mode_det != "off":
        from vla.target_detector import TargetDetector, target_range
        if not a.target:
            raise SystemExit("--detector needs --target (the instructed object's name)")
        det = TargetDetector(a.objects or [a.target], a.target, conf=0.20, device="cuda" if a.device.startswith("cuda") else "cpu")
    import os
    show = a.gui == "on" or (a.gui == "auto" and bool(os.environ.get("DISPLAY")))
    from deploy_gui import DeployGUI
    gui = DeployGUI(f"Go2 VLA: {a.instruction}", show=show)
    cam0 = sess.camera()
    K = None if cam0 is None else cam0.K
    flog = open(out / "log.jsonl", "w")
    frames, n, inter, still, reason, prev = [], 0, 0, 0, "time limit", np.zeros(3)
    seen_t, tgt_world, last_bearing, n_det, n_search = -1e9, None, 0.0, 0, 0
    search_turned, last_yaw, stall, last_heading = 0.0, None, 0, 0.0
    t0 = sess.time
    ctl.reset()
    try:
        while sess.time - t0 < a.max_seconds:
            t = sess.time - t0
            img, state, pose = rec.observe()
            state = np.r_[state[:3], prev].astype(np.float32)
            frames.append(prep_image(img))
            st = sess.state()
            scan = sess.lidar()
            c, s_ = np.cos(st.yaw), np.sin(st.yaw)
            pw = scan.points_world() if scan is not None else np.zeros((0, 3))
            dxy = pw[:, :2] - np.asarray(st.position[:2])
            pts_body = np.c_[c * dxy[:, 0] + s_ * dxy[:, 1], -s_ * dxy[:, 0] + c * dxy[:, 1]] if len(pw) else np.zeros((0, 2))
            # VLA (always runs: its command is logged and drives when the target is not in view)
            need_chunk = len(ctl.policy._queues["action"]) == 0 if getattr(ctl.policy, "_queues", None) else True
            if need_chunk and not a.no_stop_think and n > 0:
                sess.cmd_vel(0.0, 0.0, 0.0)                       # stand still while the model thinks
            tq = time.perf_counter()
            cmd = ctl.act(img, state, a.instruction)
            lat = time.perf_counter() - tq
            comp = cmd.copy()
            if vx_floor and comp[0] > a.vx_stop:          # Go2 gait dead zone (measured 7 Dec: 0.13 m/s sent -> ~0.02 walked)
                comp[0] = vx_floor + (min(comp[0], 0.30) - a.vx_stop) * (0.30 - vx_floor) / (0.30 - a.vx_stop)
            # detector
            dets, best, bearing, rng, lat_det, mode = [], None, None, None, 0.0, "vla"
            if K is None or K[0, 2] * 2 + 1 != img.shape[1]:
                cam = sess.camera()
                K = None if cam is None else cam.K
            if det is not None and K is not None:
                td = time.perf_counter()
                dets = det.detect(img, K)
                lat_det = time.perf_counter() - td
                best = det.best_target(dets)
            if best is not None:
                bearing = best.bearing
                rng = target_range(pts_body, bearing)
                seen_t, last_bearing, n_det = t, bearing, n_det + 1
                last_heading, tgt_world = st.yaw + bearing, None
                if rng is not None:
                    a_w = st.yaw + bearing
                    tgt_world = np.array([st.position[0] + rng * np.cos(a_w), st.position[1] + rng * np.sin(a_w)])
            elif t - seen_t < 3.0:     # dropout (far target flickering, or the red box leaving the top of the image up close)
                if tgt_world is not None:                              # last fix with a LiDAR range: follow it by odometry
                    v = tgt_world - np.asarray(st.position[:2])
                    bearing = float((np.arctan2(v[1], v[0]) - st.yaw + np.pi) % (2 * np.pi) - np.pi)
                    rng = float(np.hypot(*v))
                else:                                                  # direction only (too far for the LiDAR)
                    bearing = float((last_heading - st.yaw + np.pi) % (2 * np.pi) - np.pi)
            ctrl = comp.copy()
            d_img = None
            if mode_det == "guide" and bearing is not None and t - seen_t < 3.0:
                mode = "detector"
                ctrl[2] = float(np.clip(1.2 * bearing, -0.5, 0.5))
                ctrl[1] = 0.0
                ctrl[0] = 0.0 if abs(bearing) > np.radians(25) else max(comp[0], 0.26 if vx_floor else 0.15)   # 0.20 did not walk (8 Dec)
                # Ground-contact range from the box bottom (object standing on the floor, camera CAM_H above it):
                # only when the bottom is inside the image and below the horizon. Up close it is cut off and the
                # red box (on a cabinet) is above the horizon: then the LiDAR alone decides.
                d_img = None
                if best is not None and K is not None:
                    dv = best.box[3] - K[1, 2]
                    if dv > 0.03 * img.shape[0] and best.box[3] < 0.98 * img.shape[0]:
                        d_img = float(K[1, 1] * CAM_H / dv)
                far_box = d_img is not None and rng is not None and d_img > 2.0 * max(rng - 0.30, 0.0) + 0.5
                if rng is not None and rng - 0.35 <= a.arrive_m and far_box:
                    # the LiDAR return along the bearing is close, but the target's foot is far away in the image:
                    # something else is in the way (seen in the simulator: a chair 0.6 m ahead, target 3 m)
                    reason = f"blocked (an obstacle {rng - 0.35:.2f} m ahead; the {a.target} is further away)"
                    ctrl[:] = 0.0
                elif rng is not None and rng - 0.35 <= a.arrive_m:
                    reason = f"arrived (detector + LiDAR: nose {rng - 0.35:.2f} m from the {a.target})"
                    ctrl[:] = 0.0
                elif rng is None and best is not None and best.box[3] > 0.95 * img.shape[0]:
                    reason = f"arrived (detector: the {a.target} fills the bottom of the image)"
                    ctrl[:] = 0.0
            elif mode_det == "guide" and t - max(seen_t, 0.0) >= a.search_after and t >= a.search_after:
                mode, n_search = "search", n_search + 1
                ctrl[:] = (0.0, 0.0, 0.4 if last_bearing >= 0 else -0.4)
                if last_yaw is not None:
                    search_turned += abs((st.yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi)
                if search_turned >= 2 * np.pi:              # one full turn without seeing it: give up
                    reason = f"target not found (turned 360 deg searching for the {a.target})"
                    ctrl[:] = 0.0
            if mode != "search":
                search_turned = 0.0
            # operator keys in the GUI
            k = gui.keys()
            if k == "stop":
                raise OperatorStop("SPACE/ESC in the GUI")
            if gui.manual:
                mode = "manual"
                if not reason.startswith("operator take-over"):
                    reason = "operator take-over (GUI keys)"
                ctrl = gui.manual_command()
            sent = ctrl.copy()
            if safety is not None:
                safety.observe(scan)
                sent = np.array(safety.filter(st, *ctrl), float)
            iv = bool(np.abs(sent - ctrl).max() > 1e-6)          # the safety layer changed the command
            # stalled: told to go forward but held by the safety layer, or below the Go2 gait dead zone and not moving (8 Dec:
            # runs sat 0.7 m from the target for 30 s sending 0.10-0.14 m/s after the safety slow-down)
            stall = stall + 1 if (mode == "detector" and ctrl[0] > 0.05 and (sent[0] < 0.03 or (a.link != "sim" and abs(state[0]) < 0.03))) else 0
            if stall >= 30 and not reason.startswith(("arrived", "blocked")):
                # The safety layer has held the dog for 3 s while the detector steers at the target. In front of the
                # target if the image agrees it is close: box bottom cut off by the image edge (floor object up
                # close), or its ground-contact range within 0.6 m of the safety layer's front gap. Else blocked.
                gap = float(safety.last.get("front", np.nan)) if safety is not None else np.nan
                close = best is not None and (best.box[3] >= 0.98 * img.shape[0] or
                                              (d_img is not None and np.isfinite(gap) and d_img <= gap + 0.05 + 0.6))
                if close and bearing is not None and abs(bearing) < np.radians(15):
                    reason = f"arrived (safety stop {gap:.2f} m in front of the {a.target}, target centred in view)"
                else:
                    reason = f"blocked (the safety layer held the dog for 3 s on the way to the {a.target})"
                sent[:] = 0.0
            inter += iv
            sess.cmd_vel(*sent)
            front = float(safety.last.get("front", np.nan)) if safety is not None else float("nan")
            nearest = float(safety.last.get("nearest", np.nan)) if safety is not None else float("nan")
            gui.render(img, {"dets": dets, "target": a.target, "bearing": bearing, "K": K, "mode": mode,
                             "points_body": pts_body, "cmd": cmd, "cmd_comp": comp, "ctrl": ctrl, "sent": sent, "state": state,
                             "plan": ctl.plan(), "dry_run": a.dry_run,
                             "intervention": iv, "instruction": a.instruction, "t": t, "range": rng,
                             "target_xy": None if (bearing is None or rng is None) else (rng * np.cos(bearing), rng * np.sin(bearing)),
                             "front": front, "nearest": nearest, "lat_vla": lat, "lat_det": lat_det,
                             "result": reason if reason != "time limit" else None})
            sess.step(0.1)
            flog.write(json.dumps({"t": round(t, 2), "pose": np.round(pose, 3).tolist(), "mode": mode,
                                   "state": np.round(state, 4).tolist(), "cmd": np.round(cmd, 4).tolist(),
                                   "cmd_compensated": np.round(comp, 4).tolist(), "ctrl": np.round(ctrl, 4).tolist(),
                                   "sent": np.round(sent, 4).tolist(), "intervention": iv, "new_chunk": need_chunk,
                                   "target_seen": best is not None, "target_conf": None if best is None else round(best.conf, 3),
                                   "bearing_deg": None if bearing is None else round(float(np.degrees(bearing)), 1),
                                   "target_range_m": None if rng is None else round(rng, 3),
                                   "detections": [[d.name, round(d.conf, 2), round(float(np.degrees(d.bearing)), 1)] for d in dets],
                                   "safety_front_m": round(front, 3), "safety_nearest_m": round(nearest, 3),
                                   "latency_s": round(lat, 3), "latency_det_s": round(lat_det, 3)}) + "\n")
            prev = cmd
            n += 1
            last_yaw = st.yaw
            if reason.startswith(("arrived", "target not found", "blocked")):
                break
            if mode == "manual":
                continue
            still = still + 1 if (abs(cmd[0]) < 0.02 and abs(cmd[1]) < 0.02 and abs(cmd[2]) < 0.05) else 0
            if still >= 10 and mode == "vla" and mode_det != "guide":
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
            summary = {"run": run, "link": a.link, "ckpt": a.ckpt, "instruction": a.instruction, "result": reason, "vx_floor": vx_floor, "ceiling": a.ceiling,
                       "steps": n, "seconds": round(sess.time - t0, 1), "interventions": inter,
                       "intervention_rate": round(inter / max(n, 1), 3), "safety": not a.no_safety, "detector": mode_det,
                       "target": a.target, "objects": a.objects, "detector_steps": n_det, "search_steps": n_search,
                       "builtin_avoidance_off": a.link == "wifi" and not (a.keep_avoidance or a.dry_run), "dry_run": a.dry_run, **ctl.latency()}
            if scene is not None:
                summary.update(sim_split=a.sim_split, sim_episode=a.sim_episode, outcome=scene.outcome())
            (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
            print(json.dumps(summary, indent=1, default=float))
            if scene is None:
                sess.close()                # release the dog link first (an open WebRTC link stalls ffmpeg's start)
            gui.close()
            if frames:
                from common.video import write_mp4
                write_mp4(frames, out / "front.mp4", fps=10)
                if gui.frames:
                    write_mp4(gui.frames, out / "gui.mp4", fps=10)
            if scene is not None:
                scene.close()


if __name__ == "__main__":
    main()
