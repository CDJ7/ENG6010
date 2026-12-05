"""Measure the cost of one DreamerV3 update for each imagination horizon (and model size), on this machine.

    python scripts/timing.py --updates 5 --threads 2

    python scripts/timing.py --memory-only           # re-measure memory only, keep the timings in timing.json

There is no GPU in the container, so "memory" is CPU RAM: every configuration runs in its own fresh Python
process; update_mem_mb = that process's peak resident memory (ru_maxrss) after the updates minus its resident
memory just before the first update (model, optimisers and batch already built), i.e. what one update needs on
top of the model (activations of the 16 x 64 replay batch and of the imagination rollout, gradients, optimiser
state); peak_rss_mb = the process's total peak. Writes results/timing.json.
"""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import RESULTS, cap_threads, seed_all, write_json  # noqa: E402

import torch  # noqa: E402

from dreamer.agent import Agent, AgentConfig  # noqa: E402


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def measure(cfg, B=16, T=64, n=5):
    ag = Agent(cfg)
    b = {"obs": torch.randn(B, T, 45), "action": torch.rand(B, T, 3) * 2 - 1, "reward": torch.randn(B, T) * 0.1,
         "is_first": torch.zeros(B, T), "is_terminal": torch.zeros(B, T)}
    m0 = rss_mb()
    ag.train_step(b)                                   # warm-up (also allocates the optimiser state)
    t = time.time()
    for _ in range(n):
        ag.train_step(b)
    return {"update_s": round((time.time() - t) / n, 4), "update_mem_mb": round(peak_mb() - m0, 1),
            "peak_rss_mb": round(peak_mb(), 1), "params_m": round(sum(p.numel() for p in ag.parameters()) / 1e6, 3)}


def child(kw, n, threads):
    """Run one configuration in a fresh process (so peak RSS belongs to it alone)."""
    code = ("import json,sys; sys.path.insert(0, %r); from scripts.timing import measure; from scripts.common import cap_threads;"
            "cap_threads(%d); from dreamer.agent import AgentConfig; print('RESULT', json.dumps(measure(AgentConfig(**%r), n=%d)))"
            % (str(Path(__file__).resolve().parents[1]), threads, kw, n))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    return json.loads([x for x in out.splitlines() if x.startswith("RESULT")][-1][7:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--memory-only", action="store_true",
                    help="update only the memory fields of results/timing.json (timings need an idle machine)")
    a = ap.parse_args()
    cap_threads(a.threads)
    seed_all(a.seed)
    path = RESULTS / "timing.json"
    out = {"threads": torch.get_num_threads(), "device": "cpu", "torch": torch.__version__, "note": a.note,
           "batch": "16 x 64", "horizon": {}, "size": {}}
    if a.memory_only:
        out = json.loads(path.read_text())
        out["memory_note"] = (f"memory re-measured {time.strftime('%Y-%m-%d %H:%M')} with one fresh process per "
                              "configuration (timings above unchanged, from the idle-machine run)")
    confs = [("horizon", str(H), dict(horizon=H, units=128, deter=256, imag_starts=256), a.updates if H < 200 else 2)
             for H in (5, 15, 50, 200)]
    confs += [("size", "cpu_default", dict(units=128, deter=256, imag_starts=256), a.updates),
              ("size", "paper_like", dict(units=256, deter=256, imag_starts=1024), a.updates)]
    for group, name, kw, n in confs:
        r = child(kw, n if not a.memory_only else 1, a.threads)
        old = out[group].get(name, {})
        old.pop("peak_mem_mb", None)
        if a.memory_only:
            r = {**old, "update_mem_mb": r["update_mem_mb"], "peak_rss_mb": r["peak_rss_mb"]}
        out[group][name] = {**(kw if group == "size" else {}), **r}
        print(group, name, out[group][name], flush=True)
    write_json(path, out)


if __name__ == "__main__":
    main()
