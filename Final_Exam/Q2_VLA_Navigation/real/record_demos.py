#!/usr/bin/env python3
"""Record a real-dog demonstration for Q2 at 10 Hz. SENSORS ONLY: this never sends a motion command.

    python real/record_demos.py --session s1 --episode 0 --split real_train \
        --instruction "go to the red box" --target "red box" --objects "red box" "blue box" "red chair"
    python real/record_demos.py --link sim --seconds 15 --session simtest --instruction "go to the red box" --target "red box"

No SportClient is created (Go2Link(control=False)). The operator drives the dog with the Unitree handheld
controller to the named object and stops about 0.4 m in front of it, facing it; press any key here (or Ctrl+C)
to end the episode, then answer whether the dog ended within 0.75 m of the target (kept for training only if yes).
Same format as the sim demos (scripts/collect_sim_demos.py), so scripts/to_lerobot.py reads both:
    training_data/raw_real/<split>/ep_<session>_<NN>/frames.mp4   front camera, centre-cropped 4:3, 320 x 240
                                                     data.npz     state (T, 6) [vx, vy, wz from odometry
                                                                  finite differences, previous action], action (T, 3)
                                                                  [SportModeState body velocity = what the dog did],
                                                                  pose (T, 3), t (T,)
                                                     meta.json    instruction, target, objects, operator verdict
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
from envs.vla_scene import Recorder  # noqa: E402  (also puts the dog repo on sys.path)

import numpy as np  # noqa: E402

from common.video import write_mp4  # noqa: E402
from vla.policy import prep_image  # noqa: E402

RAW = Q2 / "training_data" / "raw_real"


def sport_velocity(link, yaw):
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
    vw = np.array(s.velocity[:2], float)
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
    ap.add_argument("--session", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--split", default="real_train", help="real_train / real_test")
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--target", required=True, help="the target object, e.g. 'red box'")
    ap.add_argument("--objects", nargs="*", default=[], help="all objects in the room (target included)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--success", choices=["ask", "yes", "no"], default="ask")
    ap.add_argument("--seed", type=int, default=0, help="only used by --link sim")
    a = ap.parse_args()
    from real_robot.session import Go2Link, RealGo2Session, SimLink
    sim = None
    if a.link == "sim":
        from envs.vla_scene import VlaScene, sample_episode
        spec = sample_episode("csi_simple_room", a.seed)
        scene = VlaScene(spec)
        sim, s = scene.sim, scene.session
        link = s.link
    else:
        link = (WifiLink(ip=a.ip, aes_key=a.aes_key, control=a.drive == "keyboard", stand=False,
                          keyboard=a.drive == "keyboard") if a.link == "wifi"
                else Go2Link(iface=a.iface, control=False))              # sensors only: nothing here can move the dog
        s = RealGo2Session(link, keys=a.drive != "keyboard")
    out = RAW / a.split / f"ep_{a.session}_{a.episode:02d}"
    if (out / "meta.json").exists():
        raise SystemExit(f"{out} exists: use another --episode")
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(s)
    acts, frames, states, poses, ts = [], [], [], [], []
    kb = a.link == "wifi" and a.drive == "keyboard"
    if kb:
        from common.wifi_link import KEY_HELP, QuietTTY
        print(KEY_HELP, flush=True)
        print(f"Recording {out.name}" + (f": '{a.instruction}'" if hasattr(a, "instruction") else "")
              + ". Drive with the keys; ESC stops the recording.", flush=True)
        tty = QuietTTY().__enter__()
    else:
        tty = None
        print(f"Recording {out.name}: '{a.instruction}'. Drive with the Unitree controller; any key here stops.", flush=True)
    t0, t_next = s.time, time.monotonic()
    try:
        while not (getattr(s, "keys", None) and s.keys.pressed.is_set()) \
                and not (kb and link.tele.quit_event.is_set()):
            if a.seconds and s.time - t0 > a.seconds:
                break
            img, state, pose = rec.observe()
            sv = sport_velocity(link, pose[2])
            act = sv if sv is not None else rec._vel.copy()
            frames.append(prep_image(img))
            states.append(np.r_[state[:3], acts[-1] if acts else np.zeros(3)])
            acts.append(act)
            poses.append(pose)
            ts.append(s.time - t0)
            if len(ts) % 50 == 0:
                print(f"  {len(ts)} steps", flush=True)
            if sim is not None:
                sim.cmd_vel(0.2, 0.0, 0.1)                             # simulator rehearsal only
                s.step(0.1)
            else:
                t_next += 0.1
                time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        if tty is not None:
            tty.__exit__(None, None, None)
        if sim is None:
            s.close()                       # release the dog link first (an open WebRTC link stalls ffmpeg's start)
        ok = a.success == "yes"
        if a.success == "ask":
            try:
                ok = input("Did the dog stop within 0.75 m of the target, closest to it? [y/n] ").strip().lower() == "y"
            except EOFError:
                ok = False
        write_mp4(frames, out / "frames.mp4", fps=10)
        np.savez_compressed(out / "data.npz", state=np.asarray(states, np.float32), action=np.asarray(acts, np.float32),
                            pose=np.asarray(poses, np.float32), t=np.asarray(ts, np.float32))
        meta = {"session": a.session, "episode": a.episode, "split": a.split, "instruction": a.instruction,
                "target_name": a.target, "objects_named": a.objects, "notes": a.notes, "link": a.link, "drive": "laptop keyboard" if kb else "Unitree remote",
                "frames": len(ts), "fps": 10, "image_size": [320, 240],
                "expert": {"success": bool(ok), "collision": False, "source": "operator verdict"},
                "action_source": "SportModeState velocity (body frame)",
                "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        if sim is not None:
            scene.close()
        print(f"{len(ts)} steps -> {out} (kept for training: {ok})")


if __name__ == "__main__":
    main()
