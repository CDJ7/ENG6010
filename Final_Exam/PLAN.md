# Final Exam plan (ENG 6010, Unitree Go2)

Written 5 Dec 2026 after the timing tests below. `STATUS.md` tracks progress against it.

## Hardware actually available
The work runs in a **cloud container: 4 CPU cores, 15 GB RAM, no GPU** (no laptop attached). Every budget
below is measured on it. PyTorch 2.15 CPU, MuJoCo 3.3.7 (EGL offscreen rendering).

| Measurement (2 threads) | Value |
|---|---|
| 2-D Go2 twin, random actions | ~2,000 env steps/s, reset ~9 ms |
| MuJoCo Go2 through `SimLink` + `RealGo2Session`, 10 Hz control | ~35 control steps/s (no camera); scene load ~1.3 s |
| DreamerV3 update, paper-size-ish (units 256, GRU 256, 32x32, B=16 x T=64, 512 imagination starts) | 1.1 s |
| DreamerV3 update, CPU size (units 128, GRU 256, 32x32, B=16 x T=64, 256 starts) | 0.44 s |
| same, H = 50 / H = 200 | 0.88 s / 16 s |
| Training loop incl. env + logging, train ratio 1 update / 2 env steps | ~4 env steps/s per run (2 runs in parallel) |

## Q1: DreamerV3 world model (goal reaching, obstacle avoidance)
* Own compact PyTorch DreamerV3 (`Q1_DreamerV3_WorldModel/dreamer/`), checked against the paper and
  danijar/dreamerv3. CPU-sized: units 128, GRU 256, 32 x 32 categorical, 256 imagination starts per update.
* Env: 2-D twin (from Phase 2 `goal_env.py`) at 10 Hz, 36 rays to 3 m, procedural rooms / corridors /
  boxes / cylinders + the 3 training houses; evaluation on the full MuJoCo Go2 in 3 **held-out** buildings
  (csi_office, csi_apartment, csi_warehouse) with random obstacles.
* Budgets (at ~4 env steps/s/run, 2 runs at a time):
  | Runs | Env steps each | Wall time |
  |---|---|---|
  | pilot: REINFORCE vs backprop actor gradient | 20k | ~1.5 h (parallel) |
  | main, 3 seeds | 60k | ~4 h each -> ~8 h wall |
  | latent ablation (gauss, no-h) x 2 seeds | 25k | ~2 h each |
  | symlog ablation (mse, twohot x100, mse x100) x 2 seeds | 25k | ~2 h each |
  | horizon sweep H = 5, 50 x 2 seeds; H = 200 x 1 seed, short | 25k / 5k | 2-4 h; H=200 ~5 h |
  Ablations get 2 seeds where the budget allows; the README states what ran.
* Evaluation: 60 held-out MuJoCo episodes per policy (random, Phase 2 planner + safety layer, DreamerV3,
  DreamerV3 + safety layer); dream-vs-real videos; open-loop error vs rollout step.

## Q2: VLA navigation (SmolVLA)
* SmolVLA fine-tuning (~450M parameters) is **not practical on this CPU** for a full run. Plan: build the
  MuJoCo demo dataset (LeRobotDataset), the training/eval code, run a short CPU fine-tune to prove the
  pipeline and measure it, and give exact GPU commands for the laptop. Hugging Face Hub access was added
  to this environment (5 Dec) for the weights.
* Sim demos: Phase 2 planner as the expert driving to the named object, front camera at 10 Hz, several
  instruction templates, distractors, randomised lighting / textures / starts.

## Risks
* Container restarts kill background jobs: every run checkpoints every 1,000 steps and resumes (`--resume`).
* CPU budget: the full ablation grid may not fit; the README reports what ran.
* Q2 needs a GPU for a real fine-tune.
* Sim-to-real: no real data yet; real-dog parts wait for the lab sessions.

## Questions for the user (asked 5 Dec)
1. Exam due date? 2. Objects available for Q2 in Room 101? 3. OK to upload large data to the Hugging Face Hub?
4. Reference the Canvas VLA-navigation slides (drop PDFs in `references/`)?
