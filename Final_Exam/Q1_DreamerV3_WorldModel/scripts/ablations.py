"""Run the Q1 training grid (main seeds + the three ablation studies) as a resumable job queue.

    python scripts/ablations.py --list                 # show the jobs and their state
    python scripts/ablations.py --parallel 2           # run every unfinished job, 2 at a time, resuming
    python scripts/ablations.py --only main            # one group

Each job is a `scripts/train.py` call; a job is finished when results/runs/<name>_s<seed>/done.json exists.
Jobs resume from their last checkpoint (`--resume`), so the queue can simply be restarted after a crash.
The grid (sizes chosen from the timing test in PLAN.md):

  main        default DreamerV3 (categorical z + GRU h, two-hot, symlog, H=15)    seeds 0, 1, 2   60k steps
  latent      gauss (one Gaussian vector, no h) and cat_noh (categorical z, no h)  seeds 0, 1      25k steps
  symlog      mse (raw MSE rewards / returns / inputs), twohot_x100, mse_x100      seeds 0, 1      25k steps
  horizon     H = 5, 50 (seeds 0, 1, 25k steps) and H = 200 (seed 0, 2k steps: ~11 s per update)
The ablations are compared with main_s0 / main_s1 at the same env step (25k) using eval.csv.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

Q1 = Path(__file__).resolve().parents[1]
RUNS = Q1 / "results" / "runs"
PY = sys.executable

ABL = 25000
JOBS = []
for s in (0, 1, 2):
    JOBS.append(("main", "main", s, ["--steps", "60000"]))
for s in (0, 1):
    JOBS.append(("latent", "gauss", s, ["--steps", str(ABL), "--latent", "gauss", "--no-deter"]))
    JOBS.append(("latent", "cat_noh", s, ["--steps", str(ABL), "--no-deter"]))
    JOBS.append(("symlog", "mse", s, ["--steps", str(ABL), "--head-mode", "mse"]))
    JOBS.append(("symlog", "twohot_x100", s, ["--steps", str(ABL), "--reward-scale", "100"]))
    JOBS.append(("symlog", "mse_x100", s, ["--steps", str(ABL), "--head-mode", "mse", "--reward-scale", "100"]))
    JOBS.append(("horizon", "h5", s, ["--steps", str(ABL), "--horizon", "5"]))
    JOBS.append(("horizon", "h50", s, ["--steps", str(ABL), "--horizon", "50"]))
JOBS.append(("horizon", "h200", 0, ["--steps", "2000", "--horizon", "200", "--eval-every", "1000"]))


def state(name, seed):
    d = RUNS / f"{name}_s{seed}"
    if (d / "done.json").exists():
        return "done"
    if (d / "ckpt_full" / "latest.pt").exists():
        return "partial"
    return "todo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra train.py args for every job")
    a = ap.parse_args()
    jobs = [j for j in JOBS if not a.only or j[0] in a.only or j[1] in a.only]
    if a.list:
        for g, n, s, args in jobs:
            print(f"{g:8s} {n:12s} s{s}  {state(n, s):8s} {' '.join(args)}")
        return
    logs = Q1 / "results" / "runs" / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if state(j[1], j[2]) != "done"]
    running = []
    while pending or running:
        running = [(j, p) for j, p in running if p.poll() is None]
        while pending and len(running) < a.parallel:
            g, n, s, args = pending.pop(0)
            cmd = [PY, str(Q1 / "scripts" / "train.py"), "--name", n, "--seed", str(s), "--resume",
                   "--ckpt-every", "1000", *args, *a.extra]
            f = open(logs / f"{n}_s{s}.log", "a")
            print(time.strftime("%H:%M:%S"), "start", " ".join(cmd[2:]), flush=True)
            running.append(((g, n, s), subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=Q1,
                                                        env={**os.environ})))
        time.sleep(10)
    print("all jobs finished")


if __name__ == "__main__":
    main()
