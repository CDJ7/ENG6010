"""Fine-tune SmolVLA (lerobot/smolvla_base, LeRobot 0.7.0) on a converted Q2 dataset; a thin, logged wrapper
around `lerobot-train`.

    # CPU (this exam's container; short run that proves the pipeline)
    python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only_cpu --steps 1500 --batch-size 4
    # continue from an earlier run's weights with a fresh optimiser / LR schedule
    python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only_cpu2 --steps 1500 --batch-size 8 \
        --init results/train/sim_only_cpu/checkpoints/000500/pretrained_model
    # GPU (the full run; same data, same settings as the SmolVLA paper's fine-tuning: 20k steps, batch 64)
    python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only --steps 20000 --batch-size 64 --device cuda

The single front camera is renamed to SmolVLA's `camera1` (rename_map); camera2/3 are absent and padded as
empty cameras (masked out). The VLM backbone (SmolVLM2 vision encoder + language model) stays frozen; only the
action expert (~100M of 450M parameters) is trained (SmolVLA defaults: freeze_vision_encoder, train_expert_only).
Actions: 50-step chunks (5 s at 10 Hz), flow matching, normalised with the dataset's mean / std.
Writes results/train/<name>/: config.json (this call), lerobot's checkpoints/, train.log, train.csv (step, loss,
grad norm, lr, step time), done.json (wall time).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
LINE = re.compile(r"step:(\S+) smpl:(\S+) .*?loss:(\S+) grdn:(\S+) lr:(\S+) .*?updt_s:(\S+) step_s:(\S+)")


def to_num(s):
    s = s.strip()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}
    if s and s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="name under training_data/lerobot/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-freq", type=int, default=500)
    ap.add_argument("--log-freq", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="lerobot/smolvla_base",
                    help="weights to start from: the base model or an earlier run's .../pretrained_model (fresh optimiser and LR schedule)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print the lerobot-train command only")
    a = ap.parse_args()
    out = Q2 / "results" / "train" / a.name
    root = Q2 / "training_data" / "lerobot" / a.dataset
    cmd = [str(Path(sys.executable).parent / "lerobot-train"),
           f"--dataset.repo_id=local/{a.dataset}", f"--dataset.root={root}",
           "--rename_map={\"observation.images.front\": \"observation.images.camera1\"}",
           f"--batch_size={a.batch_size}", f"--steps={a.steps}", f"--log_freq={a.log_freq}",
           f"--save_freq={a.save_freq}", "--num_workers=0" if a.device == "cpu" else "--num_workers=4",
           f"--seed={a.seed}", f"--output_dir={out}", "--job_name=" + a.name]
    if a.resume:
        cmd += ["--resume=true", f"--config_path={out}/checkpoints/last/pretrained_model/train_config.json"]
    else:
        cmd += [f"--policy.path={a.init}", f"--policy.device={a.device}", "--policy.push_to_hub=false",
                "--policy.empty_cameras=2", f"--policy.optimizer_lr={a.lr}"]
    if a.dry_run:
        print(" ".join(f"'{c}'" if "{" in c else c for c in cmd))
        return
    if out.exists() and not a.resume:
        raise SystemExit(f"{out} exists (use --resume or a new --name)")
    env = {**os.environ, "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads),
           "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}
    logdir = Q2 / "results" / "train" / "_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f"{a.name}.log"
    t0 = time.time()
    rows = []
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=Q2)
        for line in p.stdout:
            f.write(line)
            f.flush()
            m = LINE.search(line)
            if m and not (rows and rows[-1]["step"] == int(to_num(m[1]))):   # tqdm repeats the last line
                rows.append({"step": int(to_num(m[1])), "samples": int(to_num(m[2])), "loss": float(m[3]),
                             "grad_norm": float(m[4]), "lr": float(m[5]), "update_s": float(m[6]),
                             "step_s": float(m[7]), "wall_s": round(time.time() - t0, 1)})
                print(f"{a.name} step {rows[-1]['step']} loss {rows[-1]['loss']:.4f} ({rows[-1]['step_s']:.2f} s/step)",
                      flush=True)
        code = p.wait()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(a), "command": cmd, "dataset_root": str(root)}, indent=1))
    mode = "a" if a.resume and (out / "train.csv").exists() else "w"
    if rows:
        with open(out / "train.csv", mode, newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            if mode == "w":
                w.writeheader()
            w.writerows(rows)
    if code != 0:
        raise SystemExit(f"lerobot-train failed ({code}); see {log}")
    (out / "done.json").write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "steps": a.steps,
                                               "final_loss": rows[-1]["loss"] if rows else None}, indent=1))


if __name__ == "__main__":
    main()
