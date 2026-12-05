"""Measure the cost of one DreamerV3 update for each imagination horizon (and model size), on this machine.

    python scripts/timing.py --updates 5 --threads 2

There is no GPU in the container, so "memory" is the increase in the process's peak resident memory (RSS)
during the update (ru_maxrss), not GPU memory. Writes results/timing.json.
"""
import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import RESULTS, cap_threads, seed_all, write_json  # noqa: E402

import torch  # noqa: E402

from dreamer.agent import Agent, AgentConfig  # noqa: E402


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def measure(cfg, B=16, T=64, n=5):
    ag = Agent(cfg)
    b = {"obs": torch.randn(B, T, 45), "action": torch.rand(B, T, 3) * 2 - 1, "reward": torch.randn(B, T) * 0.1,
         "is_first": torch.zeros(B, T), "is_terminal": torch.zeros(B, T)}
    ag.train_step(b)
    m0 = peak_mb()
    t = time.time()
    for _ in range(n):
        ag.train_step(b)
    return {"update_s": round((time.time() - t) / n, 4), "peak_mem_mb": round(peak_mb() - m0, 1),
            "params_m": round(sum(p.numel() for p in ag.parameters()) / 1e6, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    cap_threads(a.threads)
    seed_all(a.seed)
    out = {"threads": torch.get_num_threads(), "device": "cpu", "torch": torch.__version__, "note": a.note,
           "batch": "16 x 64", "horizon": {}, "size": {}}
    # horizons, measured in increasing order so the peak-RSS increase is attributable to the larger H
    for H in (5, 15, 50, 200):
        out["horizon"][str(H)] = measure(AgentConfig(horizon=H, units=128, deter=256, imag_starts=256),
                                         n=a.updates if H < 200 else 2)
        print("H", H, out["horizon"][str(H)], flush=True)
    for name, kw in (("cpu_default", dict(units=128, deter=256, imag_starts=256)),
                     ("paper_like", dict(units=256, deter=256, imag_starts=1024))):
        out["size"][name] = {**kw, **measure(AgentConfig(**kw), n=a.updates)}
        print(name, out["size"][name], flush=True)
    write_json(RESULTS / "timing.json", out)


if __name__ == "__main__":
    main()
