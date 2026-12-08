"""Replay check: feed a recorded real run's camera frames to a checkpoint, the way real/deploy.py does, and see
what it would command. No robot involved.

    ~/venv_vla/bin/python scripts/replay_check.py --run L2_sim_real_00_INVALID_action_frame \
        --ckpt results/train/sim_real_v2_gpu/checkpoints/last/pretrained_model

Frames come from results/deploy/<run>/front.mp4 (what the policy saw, 10 Hz) and the measured velocity from that
run's log; the previous-command part of the state is the checkpoint's OWN previous command, as on the dog, so a
policy that locks onto its own output (keeps commanding the same thing whatever it sees) shows up here. The
instruction is the run's unless --instruction is given. Chunks of --n-action-steps commands, as in deploy.

Reports the mean command, how often each axis sits at its limit, and how often the command changes sign.
Writes results/eval/replay_check_<run>.json (one entry per checkpoint).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
import numpy as np  # noqa: E402

from vla.policy import LIMITS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--instruction")
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import imageio.v2 as imageio
    import torch

    from vla.policy import SmolVLAController
    d = Q2 / "results" / "deploy" / a.run
    log = [json.loads(l) for l in open(d / "log.jsonl")]
    instr = a.instruction or json.loads((d / "summary.json").read_text())["instruction"]
    frames = [f for f in imageio.get_reader(str(d / "front.mp4"))]
    T = min(len(frames), len(log))
    out_p = Q2 / "results" / "eval" / f"replay_check_{a.run}.json"
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    for ck in a.ckpt:
        torch.manual_seed(a.seed)
        ctl = SmolVLAController(ck, n_action_steps=a.n_action_steps, device=a.device)
        ctl.reset()
        prev, cmds = np.zeros(3), []
        for t in range(T):
            state = np.r_[np.asarray(log[t]["state"][:3], float), prev].astype(np.float32)
            cmd = ctl.act(frames[t], state, instr)
            cmds.append(cmd)
            prev = cmd
        c = np.array(cmds)
        at_lim = (np.isclose(c, LIMITS[:, 0], atol=1e-3) | np.isclose(c, LIMITS[:, 1], atol=1e-3)).mean(0)
        flips = (np.sign(c[1:]) != np.sign(c[:-1])).mean(0)
        name = str(Path(ck).resolve().relative_to(Q2)) if Path(ck).exists() else ck
        res[name] = {"instruction": instr, "steps": T, "mean_cmd": np.round(c.mean(0), 3).tolist(),
                     "frac_at_limit": np.round(at_lim, 3).tolist(), "sign_change_rate": np.round(flips, 3).tolist(),
                     "cmd_every_10": np.round(c[::10], 3).tolist()}
        print(name, {k: v for k, v in res[name].items() if k != "cmd_every_10"}, flush=True)
    out_p.write_text(json.dumps(res, indent=1))
    print("wrote", out_p)


if __name__ == "__main__":
    main()
