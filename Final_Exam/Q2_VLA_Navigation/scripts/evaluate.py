"""Closed-loop evaluation of Q2 policies in the MuJoCo Go2 (the real dog's code path over SimLink).

    python scripts/evaluate.py --policy expert --split test_scene                       # from the recorded demos
    python scripts/evaluate.py --policy vla --ckpt <pretrained_model dir> --tag sim_only --split test_scene
    python scripts/evaluate.py --policy vla --ckpt ... --tag sim_only_blank --instruction blank
    python scripts/evaluate.py --policy vla --ckpt ... --tag sim_only_shuf  --instruction shuffled

Episodes are the deterministic specs of collect_sim_demos.py (same scenes, objects, starts as the expert's
recorded demos of that split), so the expert row and the VLA rows are measured on identical episodes.
Per episode: success (stopped within 0.75 m of the target's edge, facing it: the target is the closest object within
+-35 deg of the heading), success_nearest (stricter: also the nearest object in any direction), wrong object
(stopped facing another object within 0.75 m), SPL, collision (any MuJoCo contact of the body with the scene), safety-layer
interventions (ticks where Phase 2's SafetyLayer(real_safety_config) changed the command), time, policy latency.
An episode ends when the policy holds still (|vx|,|vy| < 0.02 m/s and |wz| < 0.05 rad/s) for 10 ticks, on a
collision, or after --max-steps ticks.
Instruction modes: normal; blank ("" -> does the policy need language?); shuffled (the instruction of another
episode of the split, usually naming an object that is not the target; success still scored on the true
target -> a policy that reads the instruction should drop).
Writes results/eval/<tag>_<split>.json (summary + per episode) and .csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
sys.path.insert(0, str(Q2 / "scripts"))
import numpy as np  # noqa: E402

from envs.vla_scene import Recorder, VlaScene, edge_dist, stop_point  # noqa: E402

OUT = Q2 / "results" / "eval"
RAW = Q2 / "training_data" / "raw_sim"


def path_len(poses):
    p = np.asarray(poses)[:, :2]
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


def spl(success, shortest, taken):
    if not success or shortest is None or not np.isfinite(shortest):
        return 0.0
    return float(shortest / max(taken, shortest, 1e-6))


def expert_rows(split, n):
    """The expert's results come from the recorded demos of the split (they were collected with these specs)."""
    rows = []
    for d in sorted((RAW / split).glob("ep_*"))[:n]:
        m = json.loads((d / "meta.json").read_text())
        z = np.load(d / "data.npz")
        from collect_sim_demos import spec_for
        spec = spec_for(split, m["index"])
        _, shortest = stop_point(spec)
        e = m["expert"]
        L = path_len(z["pose"])
        rows.append({"index": m["index"], "scene": m["scene"], "instruction": m["instruction"],
                     "target": spec.objects[spec.target].name, "success": e["success"], "wrong_object": e["wrong_object"],
                     "success_nearest": e.get("success_nearest"), "target_bearing_deg": e.get("target_bearing_deg"),
                     "collision": e["collision"], "target_edge_m": e["target_edge_m"], "path_m": round(L, 3),
                     "shortest_m": round(shortest, 3), "spl": round(spl(e["success"], shortest, L), 4),
                     "steps": m["frames"], "time_s": round(m["frames"] * 0.1, 1), "interventions": None})
    return rows


def run_vla(spec, ctl, task, safety_on=True, max_steps=600, still_ticks=10, frames=None):
    from navigation.local import SafetyLayer
    from real_robot.session import real_safety_config
    scene = VlaScene(spec)
    try:
        sess = scene.session
        rec = Recorder(sess)
        safety = SafetyLayer(real_safety_config()) if safety_on else None
        ctl.reset()
        poses, inter, still, coll = [], 0, 0, False
        prev = np.zeros(3)
        for t in range(max_steps):
            img, state, pose = rec.observe()
            rec._prev_cmd = prev
            state = np.r_[state[:3], prev].astype(np.float32)
            poses.append(pose)
            if frames is not None:
                frames.append(img)
            cmd = ctl.act(img, state, task)
            sent = cmd.copy()
            if safety is not None:
                safety.observe(sess.lidar())
                sent = np.array(safety.filter(sess.state(), *cmd), float)
                inter += int(np.abs(sent - cmd).max() > 1e-6)
            sess.cmd_vel(*sent)
            sess.step(0.1)
            prev = cmd
            if scene.collided():
                coll = True
                break
            still = still + 1 if (abs(cmd[0]) < 0.02 and abs(cmd[1]) < 0.02 and abs(cmd[2]) < 0.05) else 0
            if still >= still_ticks:
                break
        sess.stop()
        st = sess.state()
        poses.append(np.array([st.position[0], st.position[1], st.yaw]))
        res = scene.outcome()
        res.update(collision=coll, steps=t + 1, time_s=round((t + 1) * 0.1, 1), interventions=inter,
                   timeout=bool(t + 1 >= max_steps and still < still_ticks and not coll))
        return res, poses
    finally:
        scene.close()


def summarize(rows):
    def mean(k):
        v = [float(r[k]) for r in rows if r.get(k) is not None]
        return round(float(np.mean(v)), 4) if v else None
    s = {"episodes": len(rows)}
    for k in ("success", "success_nearest", "wrong_object", "collision", "spl", "time_s", "path_m", "target_edge_m",
              "target_bearing_deg", "interventions"):
        s[k] = mean(k)
    s["success_ci95"] = round(1.96 * np.sqrt(s["success"] * (1 - s["success"]) / max(len(rows), 1)), 4) if rows else None
    if rows and rows[0].get("chunk_ms_mean") is not None:
        s["latency_chunk_ms_mean"] = mean("chunk_ms_mean")
        s["latency_step_ms_mean"] = mean("step_ms_mean")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["expert", "vla"], required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--tag")
    ap.add_argument("--split", default="test_scene")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--instruction", choices=["normal", "blank", "shuffled"], default="normal")
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--device", default="cpu", help="cpu or cuda for the SmolVLA forward pass")
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--video", type=int, default=0, help="save front-camera videos of the first N episodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.tag or a.policy
    cfg = {**vars(a), "tag": tag, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if a.policy == "expert":
        from rescore_demos import rescore                  # current success definition, from the final pose
        for d in sorted((RAW / a.split).glob("ep_*"))[:a.episodes]:
            if (d / "meta.json").exists():
                rescore(d)
        rows = expert_rows(a.split, a.episodes)
    else:
        import torch
        torch.manual_seed(a.seed)
        torch.set_num_threads(a.threads)
        from collect_sim_demos import spec_for
        from vla.policy import SmolVLAController
        ctl = SmolVLAController(a.ckpt, a.n_action_steps, device=a.device)
        rng = np.random.default_rng(a.seed)
        specs = [spec_for(a.split, i) for i in range(a.first, a.first + a.episodes)]
        part = OUT / f"{tag}_{a.split}.partial.jsonl"
        done = {}
        if part.exists():
            for line in part.read_text().splitlines():
                r = json.loads(line)
                done[r["index"]] = r
        rows = []
        for k, spec in enumerate(specs):
            i = a.first + k
            if i in done:
                rows.append(done[i])
                continue
            task = spec.instruction
            if a.instruction == "blank":
                task = ""
            elif a.instruction == "shuffled":
                others = [s.instruction for s in specs if s.objects[s.target].name != spec.objects[spec.target].name]
                task = others[rng.integers(len(others))] if others else spec.instruction
            ctl.step_times, ctl.chunk_times = [], []
            from common.video import FrameStore
            frames = FrameStore() if k < a.video else None
            t0 = time.time()
            res, poses = run_vla(spec, ctl, task, not a.no_safety, a.max_steps, frames=frames)
            _, shortest = stop_point(spec)
            L = path_len(poses)
            r = {"index": i, "scene": spec.scene, "instruction": spec.instruction, "task_given": task,
                 "target": spec.objects[spec.target].name, **res, "path_m": round(L, 3),
                 "shortest_m": round(shortest, 3), "spl": round(spl(res["success"], shortest, L), 4),
                 **ctl.latency(), "wall_s": round(time.time() - t0, 1)}
            rows.append(r)
            with open(part, "a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            if frames is not None and len(frames):
                from common.video import put_text, write_mp4
                vd = Q2 / "results" / "videos" / tag
                vd.mkdir(parents=True, exist_ok=True)
                write_mp4((put_text(f.copy(), [f"'{task}'" if task else "(blank instruction)"], (6, 16), 0.45) for f in frames), vd / f"{a.split}_ep{i:04d}.mp4", fps=10)
                np.savez_compressed(vd / f"{a.split}_ep{i:04d}.npz", pose=np.asarray(poses, np.float32),
                                    spec=json.dumps(spec.to_dict()), task=task, result=json.dumps(r, default=float))
            print(f"[{tag}/{a.split}] {i} '{task}' -> success={r['success']} wrong={r['wrong_object']} "
                  f"coll={r['collision']} edge={r['target_edge_m']} steps={r['steps']} ({r['wall_s']} s)", flush=True)
    summary = summarize(rows)
    out = {"config": cfg, "summary": summary, "episodes": rows}
    (OUT / f"{tag}_{a.split}.json").write_text(json.dumps(out, indent=1, default=float))
    keys = sorted({k for r in rows for k in r})
    with open(OUT / f"{tag}_{a.split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
