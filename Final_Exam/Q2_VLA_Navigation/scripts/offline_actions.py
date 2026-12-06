"""Offline action test: does a checkpoint predict the expert's next command on held-out demo frames?

    python scripts/offline_actions.py --ckpt results/train/sim_only_cpu/checkpoints/last/pretrained_model \
        --ckpt results/train/sim_only_cpu2/checkpoints/last/pretrained_model --split val --episodes 6 --every 15

For every --every-th frame of the first --episodes demos of the split, the policy gets the recorded front image,
state and instruction, predicts a fresh chunk (n_action_steps=1 and a reset before each frame, so no queued
actions) and its first command is compared with the expert's recorded command at that frame. Baselines on the same
frames: zero command, the mean command of the training set (training_data/stats.json), and repeating the previous
command (which is part of the state input: a policy could score well offline by copying it).
--baselines-only recomputes the baselines into an existing result file without loading any model.
Metrics: mean absolute error per axis [vx, vy, wz], and for frames where the expert turns (|wz| > 0.1 rad/s) the
fraction where the model turns the same way. Commands are clamped like the controller's.
Writes results/eval/offline_actions_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
import numpy as np  # noqa: E402

from vla.policy import clamp_cmd  # noqa: E402

RAW = Q2 / "training_data" / "raw_sim"


def frames_of(path):
    import imageio.v2 as imageio
    r = imageio.get_reader(str(path))
    try:
        return [f for f in r]
    finally:
        r.close()


def samples(split, episodes, every):
    out = []
    for d in sorted((RAW / split).glob("ep_*"))[:episodes]:
        m = json.loads((d / "meta.json").read_text())
        z = np.load(d / "data.npz")
        fr = frames_of(d / "frames.mp4")
        T = min(len(fr), len(z["action"]))
        for t in range(0, T, every):
            out.append({"episode": m["index"], "t": t, "img": fr[t], "state": z["state"][t].astype(np.float32),
                        "action": clamp_cmd(z["action"][t]), "task": m["instruction"]})
    return out


def metrics(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    turn = np.abs(true[:, 2]) > 0.1
    return {"mae_vx": round(float(np.abs(pred[:, 0] - true[:, 0]).mean()), 4),
            "mae_vy": round(float(np.abs(pred[:, 1] - true[:, 1]).mean()), 4),
            "mae_wz": round(float(np.abs(pred[:, 2] - true[:, 2]).mean()), 4),
            "turn_frames": int(turn.sum()),
            "turn_direction_agree": round(float((np.sign(pred[turn, 2]) == np.sign(true[turn, 2])).mean()), 4)
            if turn.any() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baselines-only", action="store_true")
    a = ap.parse_args()
    import torch
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    from vla.policy import SmolVLAController
    S = samples(a.split, a.episodes, a.every)
    true = np.array([s["action"] for s in S])
    st = json.loads((Q2 / "training_data" / "stats.json").read_text())["raw_sim"]["train"]
    mean = clamp_cmd(st["action_mean"])
    base = {"zero": metrics(np.zeros_like(true), true), "train_mean": metrics(np.tile(mean, (len(S), 1)), true),
            "repeat_previous_command": metrics(np.array([clamp_cmd(s["state"][3:6]) for s in S]), true)}
    out = Q2 / "results" / "eval" / f"offline_actions_{a.split}.json"
    if a.baselines_only:
        res = json.loads(out.read_text())
        assert res["true"] == np.round(true, 4).tolist(), "frames differ from the saved run"
        res["baselines"] = base
        out.write_text(json.dumps(res, indent=1))
        print("baselines", base)
        return
    res = {"config": {**vars(a), "frames": len(S), "started": time.strftime("%Y-%m-%d %H:%M:%S")},
           "baselines": base, "checkpoints": {}}
    for ck in a.ckpt:
        ctl = SmolVLAController(ck, n_action_steps=1)
        pred, t0 = [], time.time()
        for s in S:
            ctl.reset()
            torch.manual_seed(a.seed)                       # same flow-matching noise for every checkpoint
            pred.append(ctl.act(s["img"], s["state"], s["task"]))
        name = str(Path(ck).resolve().relative_to(Q2)) if Path(ck).exists() else ck
        res["checkpoints"][name] = {**metrics(pred, true), "wall_s": round(time.time() - t0, 1),
                                    "pred": np.round(pred, 4).tolist()}
        print(name, {k: v for k, v in res["checkpoints"][name].items() if k != "pred"}, flush=True)
    res["true"] = np.round(true, 4).tolist()
    res["frames_index"] = [[s["episode"], s["t"]] for s in S]
    print("baselines", res["baselines"])
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
