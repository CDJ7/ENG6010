"""Collect the 5,000 random-action warm-up steps (DreamerV3 prefill) in the 2-D Go2 twin.

    python scripts/collect_prefill.py --steps 5000 --seed 0     # -> training_data/sim_prefill/ep_XXXX.npz

Actions are uniform in [-1, 1]^3 (forward-only vx mapping, so the dog never backs up). Every training run loads
this same prefill, so all runs start from identical data.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import DATA, cap_threads, seed_all, write_json  # noqa: E402

cap_threads()
import numpy as np  # noqa: E402

from dreamer.replay import save_episode  # noqa: E402
from envs.go2_nav_2d import Go2Nav2D, NavConfig  # noqa: E402
from scripts.rollout import run_episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "sim_prefill"))
    a = ap.parse_args()
    seed_all(a.seed)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    env = Go2Nav2D(NavConfig(), seed=a.seed)
    rng = np.random.default_rng(a.seed + 1)
    total, i, rows = 0, 0, []
    while total < a.steps:
        ep, s = run_episode(env, lambda o, f: rng.uniform(-1, 1, 3), {"seed": a.seed * 100_000 + i},
                            meta={"source": "sim_prefill", "policy": "uniform_random"})
        save_episode(out / f"ep_{i:04d}.npz", ep)
        total += len(ep["reward"])
        rows.append(s)
        i += 1
    summary = {"episodes": i, "steps": total, "successes": int(sum(r["success"] for r in rows)),
               "collisions": int(sum(r["collision"] for r in rows)), "seed": a.seed, "args": vars(a),
               "env_config": NavConfig().to_dict()}
    write_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
