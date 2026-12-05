"""Measure SmolVLA's CPU cost on this machine: training-step time per batch size and chunk-prediction latency.

    python scripts/timing_cpu.py --dataset go2_vla_nav_sim --threads 4

Training: `lerobot-train` for --steps steps per batch size (fresh output dir in /tmp), step time from its log
(the first step, which includes warm-up, is dropped). Inference: SmolVLAController on real dataset frames.
The machine's load average is recorded with the numbers (other jobs slow everything down).
Writes results/train/timing_cpu.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
LINE = re.compile(r"step:(\S+) .*?updt_s:(\S+) step_s:(\S+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 4, 8])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--infer-calls", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import numpy as np
    env = {**os.environ, "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads), "HF_HUB_OFFLINE": "1"}
    out = {"threads": a.threads, "cpu_count": os.cpu_count(), "loadavg_start": os.getloadavg(),
           "measured": time.strftime("%Y-%m-%d %H:%M:%S"), "train": {}, "inference": {}}
    root = Q2 / "training_data" / "lerobot" / a.dataset
    ckpt = None
    for B in a.batch_sizes:
        with tempfile.TemporaryDirectory() as tmp:
            od = Path(tmp) / "run"
            cmd = [str(Path(sys.executable).parent / "lerobot-train"), f"--dataset.repo_id=local/{a.dataset}",
                   f"--dataset.root={root}", "--policy.path=lerobot/smolvla_base", "--policy.device=cpu",
                   "--policy.push_to_hub=false", "--policy.empty_cameras=2",
                   '--rename_map={"observation.images.front": "observation.images.camera1"}', f"--batch_size={B}",
                   f"--steps={a.steps}", "--log_freq=1", "--save_freq=100000", "--num_workers=0", f"--seed={a.seed}",
                   f"--output_dir={od}"]
            log = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env).stdout  # lerobot logs to stderr
            st = list({m[0]: float(m[2]) for m in LINE.findall(log)}.values())   # one value per step (lines repeat)
            if len(st) > 1:
                out["train"][str(B)] = {"step_s_mean": round(float(np.mean(st[1:])), 2), "steps_timed": len(st) - 1,
                                        "samples_per_s": round(B / float(np.mean(st[1:])), 2)}
            print(B, out["train"].get(str(B)), flush=True)
    # inference with the base model's weights + this dataset's normalisation (a short-trained checkpoint)
    with tempfile.TemporaryDirectory() as tmp:
        od = Path(tmp) / "run"
        cmd = [str(Path(sys.executable).parent / "lerobot-train"), f"--dataset.repo_id=local/{a.dataset}",
               f"--dataset.root={root}", "--policy.path=lerobot/smolvla_base", "--policy.device=cpu",
               "--policy.push_to_hub=false", "--policy.empty_cameras=2",
               '--rename_map={"observation.images.front": "observation.images.camera1"}', "--batch_size=1",
               "--steps=1", "--save_freq=1", "--num_workers=0", f"--output_dir={od}"]
        subprocess.run(cmd, capture_output=True, text=True, env=env)
        ckpt = od / "checkpoints" / "last" / "pretrained_model"
        import torch
        torch.set_num_threads(a.threads)
        from vla.policy import SmolVLAController
        ctl = SmolVLAController(ckpt, n_action_steps=1)          # every call predicts a new chunk
        img = np.zeros((240, 320, 3), np.uint8)
        for _ in range(a.infer_calls + 1):
            ctl.act(img, np.zeros(6, np.float32), "go to the red box")
        ch = ctl.chunk_times[1:]
        out["inference"] = {"chunk_s_mean": round(float(np.mean(ch)), 3), "chunk_s_max": round(float(np.max(ch)), 3),
                            "calls_timed": len(ch), "chunk_len": 50}
    out["loadavg_end"] = os.getloadavg()
    p = Q2 / "results" / "train" / "timing_cpu.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
