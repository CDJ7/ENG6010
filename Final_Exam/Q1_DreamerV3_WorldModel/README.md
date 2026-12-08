# Q1: A DreamerV3 world model for goal-reaching navigation on the Unitree Go2

> **Status:** complete. Simulation runs finished on 6 Dec 2026; the real-dog session (s1) also ran on 6 Dec 2026
> (section 10). Every number in this README is copied from a file that a
> script wrote; the file is named next to the number.

> **YouTube video (Q1, real Go2 runs):** https://youtu.be/GXwyqaWj-8w

## 0. Summary

A from-scratch PyTorch implementation of DreamerV3 (RSSM world model with a GRU and 32×32 categorical latent,
symlog / two-hot heads, KL balancing with free bits, imagination actor-critic with return normalisation) learns
to drive the Go2 to a goal while avoiding obstacles, from a 36-ray LiDAR, the goal's distance and bearing, the
measured velocity and the previous action. It trains in a fast 2-D twin of the Go2 with domain randomisation and
is evaluated, never trained, in the full MuJoCo Go2 simulator (the real dog's code path) in three **held-out**
buildings, against random actions and the Phase 2 planner. Three ablation studies answer the theory questions:
(1) categorical + deterministic latent vs a single Gaussian vs no GRU state, (2) symlog / two-hot vs plain MSE,
also with rewards ×100, (3) imagination horizon H ∈ {5, 15, 50, 200}. All of it ran on a 4-core CPU.
On the **real Go2** (section 10), the sim-trained actor with the Phase 2 safety layer reached the taped goal in
14 of 16 runs (four courses, no contacts, no take-overs), and the world model predicted real LiDAR about as well
as MuJoCo LiDAR.

## 1. The task

| Item | Choice |
|---|---|
| Robot | Unitree Go2 (sim: MuJoCo Go2 with the RL locomotion policy; real: SportClient velocity commands) |
| Control rate | 10 Hz (one action per 0.1 s) |
| Goal | a point 1.5–6 m away (geodesic) in a building with furniture and random boxes / cylinders |
| Success | robot centre within **0.35 m** of the goal, no collision, within 400 steps (40 s) |
| Training | 2-D Go2 twin (`envs/go2_nav_2d.py`), domain randomised |
| Testing | MuJoCo Go2 through `RealGo2Session(SimLink(sim))` in `csi_office`, `csi_apartment`, `csi_warehouse` (never seen in training) |

## 2. Folder layout

```
Q1_DreamerV3_WorldModel/
├── dreamer/            DreamerV3: dists.py (symlog, two-hot, categorical ST, KL), networks.py, rssm.py, agent.py, replay.py
├── envs/               world.py (procedural + house maps), go2_nav_2d.py (training twin), go2_nav_mujoco.py (evaluation)
├── scripts/            collect_prefill, train, ablations (job queue), evaluate, openloop, dream_video, make_videos,
│                       make_plots, make_data_readme, build_floor_maps, timing
├── training_data/      sim_prefill/, sim_replay/, real_teleop/, floor_maps/, README.md (schema, counts, plots)
├── real/               record_teleop.py (sensors only), convert_to_replay.py, deploy.py, LAB_CHECKLIST.md
├── results/            runs/<name>_s<seed>/ (config, csv logs, final.pt), eval_mujoco/, openloop/, plots/, summary.json
├── media/              videos + YOUTUBE.md
├── report/             build_docx.py -> Q1_report.docx
└── tests/              pytest: symlog/symexp, two-hot, action scaling, observation building, dataset conversion
```

## 3. Observation, action and reward

### 3.1 Observation x_t (a dict, flattened to 45 numbers for the encoder)

| Key | Size | Content |
|---|---|---|
| `lidar` | 36 | nearest return per 10° sector, body frame, 0 = straight ahead, clipped to [0, 3] m |
| `goal` | 2 | [ρ, θ]: distance (m) and bearing (rad, + = left) of the goal in the body frame; θ enters as (sin θ, cos θ) |
| `vel` | 3 | measured [vx, vy, wz] (twin: lagged true velocity + noise; MuJoCo / real: finite difference of the odometry pose) |
| `prev_action` | 3 | a_{t-1} in [-1, 1] |

The MuJoCo and real LiDAR come from the Go2's L1 point cloud (`rt/utlidar/cloud_deskewed` on the dog): points
between 0.12 and 0.60 m above the floor are binned into the 36 sectors (`envs/go2_nav_mujoco.py: Go2Observer`), so the
same function feeds the policy in simulation and on the dog.

### 3.2 Action a_t ∈ [-1, 1]³ → velocity command

| Component | Mapping | Range |
|---|---|---|
| vx | (a₀ + 1) / 2 × 0.3 m/s | 0 … 0.3 m/s (no reversing: the dog's LiDAR blind spot is behind it) |
| vy | a₁ × 0.15 m/s | ±0.15 m/s |
| wz | a₂ × 0.5 rad/s | ±0.5 rad/s |

Clamped to the project limits (0.3 m/s, 0.5 rad/s) in `envs/go2_nav_2d.py: action_to_cmd` and tested in
`tests/test_env_and_obs.py`.

### 3.3 Reward (deliberately different scales)

| Term | Value | Typical size per step |
|---|---|---|
| progress | 1.0 × (decrease of the **geodesic** distance to the goal, m) | ~0.03 at full speed |
| time | −0.005 | 0.005 |
| collision | −10, episode ends (`is_terminal`) | 10 |
| arrival | +10, episode ends (`is_terminal`) | 10 |

The terms span more than three orders of magnitude (median |r| of the dense terms 0.005 vs ±10 at the end;
`training_data/stats.json`), which is the setting where DreamerV3's symlog / two-hot heads are meant to matter
(ablation 8.2 tests exactly this, and again with all rewards ×100).

## 4. Environments

### 4.1 Training: the 2-D Go2 twin (`envs/go2_nav_2d.py`)

A 5 cm occupancy-grid world, the Go2 body as a 0.70 × 0.31 m rectangle, 10 Hz with 2 integration sub-steps. Worlds
are drawn per episode: 45 % rooms with random boxes / cylinders, 25 % corridors, 30 % the three **training**
MuJoCo houses (`csi_simple_room`, `scenesmith_house_185`, `scenesmith_house_186`) rasterised from their MuJoCo
models (`scripts/build_floor_maps.py`) plus random obstacles. Domain randomisation per episode:

| Randomised | Range | Why |
|---|---|---|
| command → velocity lag | 0.08–0.30 s (first-order) | the real Go2's gait controller lags the command |
| velocity gain | 0.85–1.10 | the dog walks a little faster / slower than commanded |
| command noise | σ 0.03 | slip |
| LiDAR noise | σ 0–0.03 m | sensor noise |
| LiDAR ray dropout | 0–5 % of rays → max range | dark / shiny surfaces |
| velocity noise | σ 0.02 | odometry noise |

### 4.2 Evaluation: MuJoCo Go2 in held-out buildings (`envs/go2_nav_mujoco.py`)

The full MuJoCo Go2 (legged locomotion policy, simulated L1 LiDAR point cloud) driven through the **same code
path as the real dog** (`RealGo2Session(SimLink(sim))`, from the Phase 2 repo). Three buildings never used in
training (`csi_office`, `csi_apartment`, `csi_warehouse`), with 2–5 random boxes / cylinders added per episode
(`episode_world`, seeded), start and goal 2–6 m apart (geodesic) with ≥ 0.75 m clearance, inside the largest
open region of the building. That region is small in the office, so most standard episodes are short (section 7);
a second, **harder set** (`--hard`: 4–10 m, ≥ 0.55 m clearance, so also narrower passages, and longer than any
training goal) tests longer routes. A collision is any
MuJoCo contact between the robot and the scene. The policy acts with its mode action, but DreamerV3 samples the
posterior latent z at every step, so each episode's random stream is seeded from (seed, building, episode)
(`scripts/evaluate.py: episode_seed`): every episode is reproducible on its own, and the videos replay evaluated
episodes. The simulator itself is deterministic (`results/eval_mujoco/checks/README.md`).

## 5. DreamerV3 implementation (`dreamer/`)

### 5.1 World model

| Part | Implementation |
|---|---|
| Encoder | symlog(x) → MLP (2 × 128, LayerNorm, SiLU) → embedding |
| Sequence model | GRU, h_t = f(h_{t-1}, z_{t-1}, a_{t-1}), 256 units |
| Posterior / prior | q(z_t \| h_t, e_t), p(z_t \| h_t): **32 categorical variables × 32 classes**, 1 % uniform mix ("unimix"), straight-through gradients |
| Decoder | MLP → x̂_t, loss = MSE in **symlog** space (predictions are symexp'ed back) |
| Reward head | **two-hot** over 255 bins spaced uniformly in symlog space on [−20, 20]; output layer zero-initialised |
| Continue head | Bernoulli, BCE (c_t = 0 at `is_terminal`) |
| KL | L_dyn = max(1, KL[sg(q) ‖ p]) × **0.5**, L_rep = max(1, KL[q ‖ sg(p)]) × **0.1** (balancing + free bits 1 nat) |

### 5.2 Actor-critic in imagination

| Part | Implementation |
|---|---|
| Imagination | from 256 posterior states of the batch, roll the prior for **H = 15** steps with actions from the actor |
| Returns | λ-returns, γ = 0.997, λ = 0.95, discounts × the predicted continue flag |
| Critic | two-hot over the same 255 symlog bins, regularised toward a **slow EMA critic** (mix 0.02 per update) |
| Return normalisation | advantages divided by max(1, S), S = EMA (0.99) of the 5th–95th percentile range of the returns |
| Actor | bounded normal (tanh mean, σ ∈ [0.1, 1]), **REINFORCE** gradients (as in the published DreamerV3) + entropy bonus 3e-4 |
| Optimisers | Adam, LR 1e-4 (world model), 3e-5 (actor, critic), gradient clipping 1000 / 100 |

### 5.3 Training loop (`scripts/train.py`)

5,000-step random-action prefill (`training_data/sim_prefill/`), then one update every 2 environment steps
(replay ratio: 16 × 64 = 1,024 replayed steps per update, i.e. 512 per env step) on batches of 16 sequences × **64 steps** sampled uniformly from the
replay buffer; evaluation every 5,000 steps on 30 fixed 2-D episodes (seeds 10000+); checkpoints every 1,000
steps (resumable).

### 5.4 What is smaller than the paper, and why

| | Paper (smallest size, XS) | Here | Reason |
|---|---|---|---|
| MLP units | 256 | 128 | CPU: one update costs 0.44 s at this size vs 1.54 s at units 256 with 1,024 starts (`results/timing.json`) |
| GRU | 256 | 256 | unchanged |
| Latent | 32 × 32 | 32 × 32 | unchanged |
| Imagination starts | all B × T = 1,024 | 256 random | 4× cheaper actor-critic update |
| Env steps | 10⁵–10⁷ | 60k (main) / 25k (ablations) | compute budget, see section 6 |

**Actor gradient.** REINFORCE, as in the published DreamerV3. A first pilot comparing it with back-propagation through
the learned dynamics was invalidated by a bug (imagined actions were clipped before the REINFORCE log-probability,
which drove the actor's mean into saturation; details and the discarded runs in
`results/invalid_actor_clip_bug/NOTE.md`). After the fix, three 5,000-step pilots checked the actor and its learning
rate (2-D evaluation on the 30 fixed episodes, `results/runs/pilot2_*/eval.csv`):

| Pilot | actor LR | success at 0 / 2.5k / 5k steps | collision at 5k | SPL at 5k |
|---|---|---|---|---|
| `pilot2_a3e5_s0` | 3e-5 (paper) | 0 % / 7 % / 30 % | 50 % | 0.17 |
| `pilot2_a3e5_s1` | 3e-5 (paper) | 0 % / 0 % / 57 % | 37 % | 0.45 |
| `pilot2_a1e4_s0` | 1e-4 | 0 % / 3 % / 30 % | 57 % | 0.21 |

The paper's learning rate learns as fast as a 3× larger one, so all runs use the paper's 3e-5.

## 6. Compute and runs

All runs ran in a cloud container with **4 CPU cores, 15 GB RAM, no GPU**, 1 thread per run, 3 runs in parallel.
Update cost per imagination horizon (2 threads, idle machine; memory = extra RAM one update needs on top of the
model, each configuration in its own process; `results/timing.json`):

| Horizon H | Update (s) | Update memory (MB) |
|---|---|---|
| 5 | 0.328 | 177 |
| 15 | 0.457 | 200 |
| 50 | 0.929 | 372 |
| 200 | 10.74 | 1,057 |

The H = 200 update is 23× the H = 15 update (the 200-step rollout is sequential and every step goes through the
GRU, the prior and the actor, and back-propagation stores all of them), so H = 200 got only a short 2,000-step run.

| Group | Runs | Env steps | Seeds |
|---|---|---|---|
| main | DreamerV3 as in section 5 | 60,000 | 0, 1, 2 |
| latent | `gauss` (one 64-d Gaussian z, no h), `cat_noh` (32 × 32 categorical z, no h) | 25,000 | 0, 1 |
| symlog | `mse` (no symlog, MSE reward / critic), `twohot_x100`, `mse_x100` (rewards × 100) | 25,000 | 0, 1 |
| horizon | H = 5, 50 | 25,000 | 0, 1 |
| horizon | H = 200 | 2,000 | 0 |

`python scripts/ablations.py --list` shows the grid and the state of each run.

## 7. Results: learning and held-out evaluation

### 7.1 Learning in the 2-D twin

![learning curves](results/plots/q1_main_learning_curves.png)

| Seed | Env steps | 2-D success | 2-D collision | 2-D SPL | Wall time |
|---|---|---|---|---|---|
| main_s0 | 60,000 | 93 % | 7 % | 0.89 | 7.6 h |
| main_s1 | 60,000 | 93 % | 7 % | 0.85 | 7.6 h |
| main_s2 | 60,000 | 90 % | 10 % | 0.83 | 7.6 h |

(30 fixed held-out 2-D episodes every 5,000 steps, `results/runs/main_s*/eval.csv`; mean 92 % ± 1.6 % over seeds,
`results/summary.json`.) All three seeds pass 70 % by 10,000 steps (1.5 h) and keep improving slowly to 60,000.
The world-model losses fall steadily and the actor's entropy shrinks as it commits
(`results/plots/q1_main_world_model_losses.png`).

### 7.2 Held-out MuJoCo Go2 (never trained on)

![mujoco eval](results/plots/q1_mujoco_eval.png)

Standard set, 60 episodes (20 per building), identical for every policy (`results/eval_mujoco/<policy>.json`):

| Policy | Success | Collision | SPL | Time to goal (s) | Safety interventions / episode |
|---|---|---|---|---|---|
| random actions | 10 % | 90 % | 0.08 | 13.4 | – |
| Phase 2 planner (map-free LiDAR occupancy grid + planner + its safety layer) | 95 % | 0 % | 0.91 | 9.0 | – |
| **DreamerV3 main_s0** (actor only) | **98 %** | 1.7 % | 0.94 | 10.3 | – |
| **DreamerV3 main_s1** | **95 %** | 5 % | 0.89 | 10.5 | – |
| **DreamerV3 main_s2** | **100 %** | 0 % | 0.94 | 10.0 | – |
| DreamerV3 main_s0 + Phase 2 safety layer | 98 % | 1.7 % | 0.94 | 10.4 | 13.8 |
| DreamerV3 main_s0 in the 2-D twin (same episodes) | 100 % | 0 % | 0.98 | 8.5 | – |

* **The policy transfers from the 2-D twin to the legged MuJoCo robot in unseen buildings** with almost no loss
  (s0: 100 % → 98 %; mean of the three seeds in MuJoCo 98 %). The domain randomisation of the twin (lag,
  velocity noise, LiDAR dropout, speed scaling) is the reason the gap is small; the MuJoCo episodes take ~20 %
  longer (10.3 s vs 8.5 s), because the real gait accelerates and turns more slowly than the twin.
* **It is as good as the hand-built Phase 2 stack** on these episodes: the planner never collides, but in 3
  warehouse episodes (#5, #8, #13, the three longest of the set, 4.7–5.2 m) it never moves at all (path 0 m for
  60 s): its planner reports *no path* to the goal on every re-plan (checked with its verbose log on #8), while
  DreamerV3 needs no map and simply drives toward the goal bearing, around what it meets. DreamerV3 collides in 1–3 of 60.
* **The safety layer changed the command 13.8 times per episode on average but did not prevent the one s0
  collision** (csi_apartment #12, 5.3 s in, the same episode with and without it): in that episode it never
  fired (0 interventions), i.e. it did not see the contact coming (`media/q1_mission_dreamer_safety_csi_apartment_ep12.mp4`).
* **Caveat: these episodes are short.** The median shortest path is 1.85 m (range 1.66–5.22 m, office ≤ 1.9 m;
  `shortest_m` in the CSVs is the geodesic minus the 0.35 m arrival radius), because start and goal must lie in
  the building's largest region with 0.75 m clearance. The harder set below tests longer routes.

### 7.3 Harder held-out set (goals 4–10 m)

Same three held-out buildings, 20 new episodes each (indices 1000+), with the start–goal distance drawn from 4–10 m
and at least 0.55 m clearance at start and goal (`scripts/evaluate.py --hard`; median shortest path 4.39 m instead
of 1.85 m). Episodes and seeds are identical for every row.

| Policy (60 episodes) | success | collision | time-out | SPL | path / shortest | interventions / ep |
|---|---|---|---|---|---|---|
| DreamerV3 main_s0 | 93 % | 3.3 % | 3.3 % | 0.83 | 1.14 | – |
| DreamerV3 main_s1 | 90 % | 10 % | 0 % | 0.79 | 1.16 | – |
| DreamerV3 main_s2 | 78 % | 8.3 % | 13 % | 0.68 | 1.20 | – |
| DreamerV3 main_s0 + safety layer | 93 % | 0 % | 6.7 % | 0.83 | 1.14 | 105 (median 61) |
| DreamerV3 main_s0 in the 2-D twin (same episodes) | 83 % | 15 % | 1.7 % | 0.79 | 1.06 | – |
| Phase 2 planner | 37 % | 0 % | 63 % | 0.35 | 1.05 | 0.2 |
| random | 0 % | 100 % | 0 % | 0 | – | – |

(`results/eval_mujoco/*_hard.json`, plot `results/plots/q1_mujoco_eval_hard.png`. With 60 episodes the 95 %
interval on a 90 % success rate is about ±8 points.)

* **Longer goals separate the policies.** The three DreamerV3 seeds go from 95–100 % (standard set) to
  78–93 % (mean 87 %); seed 2 times out most often (8 of 60 episodes).
* **The safety layer removes the collisions without losing success** (2 collisions → 0, success stays 93 %).
  Episode by episode it changes outcomes both ways: office #6 (a collision) and office #12 (a time-out) now
  succeed, office #11 becomes a time-out instead of a collision, and office #7 and warehouse #2 (successes without
  it) time out. It is busy on long routes: it changes the command on a median 61 ticks per episode (262 ticks on
  average per episode).
* **On long routes the actor does better in MuJoCo than in its own 2-D twin** (93 % vs 83 %, 3.3 % vs 15 %
  collisions, same episodes; one seed, so a hint rather than a result). This was not investigated; one candidate is the twin's
  domain randomisation (lag, speed scaling, LiDAR dropout), which can be harsher than the MuJoCo Go2. On the standard
  set the order was the other way (100 % vs 98 %).
* **The planner fails by not starting.** In 37 of its 38 failures the dog never moved (path 0.00 m). On the standard
  set the same symptom was the planner's "no path" on the inflated map (checked in its verbose log); it was not
  re-checked episode by episode here. When it does find a path it is the most direct policy
  (1.05 × shortest).
* **DreamerV3 failures of main_s0:** two office collisions (#6, #11), one office time-out (#12, 5.3 m left) and
  one warehouse time-out (#15, 2.3 m left).

### 7.4 Videos

`media/` (YouTube links in `media/YOUTUBE.md`): DreamerV3 missions in each held-out building, the Phase 2 planner
on the same warehouse episode (where it times out), the one collision (with and without the safety layer), and
`q1_training_progress_main_s0.mp4` (the 5k, 30k and 60k checkpoints on the same three 2-D episodes; in the second
episode, seed 10001, both the 5k and the 60k actor collide within 3 steps while the 30k one succeeds:
`media/q1_training_progress_main_s0.json`). Real-dog runs: `media/q1_real_G1.mp4` … `q1_real_G4.mp4`, log replays of the
counted runs per goal (section 10.2). Videos re-run an
evaluated episode with the same seeds and reproduce it exactly (e.g. the csi_apartment #12 collision: step 53,
path 1.558 m, as in `results/eval_mujoco/dreamer_main_s0.csv`; `results/eval_mujoco/checks/README.md`).

## 8. Ablations (the theory questions)

### 8.1 Why a categorical latent plus a deterministic state?

Three world models, everything else identical, 25k env steps each (2-D evaluation, 30 episodes every 5k steps;
`results/runs/<run>/eval.csv`, `train.csv`; `results/summary.json` → `latent`):

| Variant | seeds | 2-D success at 25k (per seed) | decoder loss (22.5–25k) | KL dyn (nats) | actor entropy |
|---|---|---|---|---|---|
| **main**: 32 × 32 categorical z + GRU h (256) | 3 | **82 %** (87, 83, 77) | 0.56–0.58 | 1.8 | 0.6–1.4 |
| `gauss`: one diagonal Gaussian z, no GRU h | 2 | 38 % (0, 77) | 1.34–1.35 | 8.1–8.6 | 2.3–2.8 |
| `cat_noh`: categorical z, no GRU h | 2 | 48 % (30, 67) | 1.28–1.30 | 2.6–2.8 | 1.4–2.6 |

Success over training (every 5k steps, 0k → 25k): main 0.57 / 0.73 / 0.73 / 0.73 / 0.87 (s0); gauss_s0 never
exceeds 7 % while gauss_s1 reaches 80 % at 20k; cat_noh_s0 is at 0 % until 15k.

* **Without the deterministic path the model cannot remember.** Both variants without h have a decoder loss more than
  twice main's: a single LiDAR scan does not show what is behind the dog or how fast it is turning, and with no
  recurrent state the model has to squeeze all history into one stochastic sample per step.
* **The Gaussian latent is the least stable.** Its KL is 4–5 × main's (the free-bits floor is 1 nat), and one seed
  never learns to drive (0 % at 25k: 17 % collisions, the rest run out of time; mean episode 371 of 400 steps) while the other ends at 77 %. The
  categorical variant without h learns in both seeds, slowly.
* **Open-loop prediction shows the same thing from another angle** (`results/openloop/<run>_h50.json`; main at its
  60k weights, the ablations at 25k, so main has more training): the Gaussian model's 1-step LiDAR error is 0.46 m,
  barely below its posterior reconstruction floor of 0.44 m, and it then grows only to 0.66 m at step 50, because it
  predicts a blurred, nearly constant scan; main's error starts at 0.26 m and grows to 1.05 m. Main's model is
  sharper but compounds error; the Gaussian one is uniformly vague, and a vague model gives the actor little to plan
  with.
* **Cost:** one update takes 0.89 s for main, 0.83 s for cat_noh and 0.36 s for gauss (on this CPU). The
  categorical latent and the GRU make main 2.5 × slower per update than the Gaussian model, which here is worth it:
  at the same number of env steps main is the only variant that learns reliably.

With 2 seeds per ablation the spread is large (gauss: 0 % and 77 %); the ranking main > cat_noh ≈ gauss in
success and the 2 × decoder loss without h are the robust findings.

### 8.2 Why symlog and two-hot?

`mse` replaces the two-hot heads (reward, critic) by plain regression and turns off symlog on inputs and targets;
`_x100` multiplies every reward by 100 (same task, different scale). 25k env steps, 2 seeds each
(`results/runs/<run>/eval.csv`, `grads.csv`; `results/summary.json` → `symlog`):

| Variant | 2-D success at 25k (per seed) | collision | median gradient norm, world model / critic (seed 0) | largest | updates over the clip (WM 1000 / critic 100) |
|---|---|---|---|---|---|
| **main** (symlog + two-hot) | **82 %** (87, 83, 77; 3 seeds) | 17 % | 5.3 / 1.9 | 92 / 10 | 0 % / 0 % |
| twohot_x100 | 72 % (73, 70) | 28 % | 5.6 / 3.2 | 92 / 10 | 0 % / 0 % |
| mse | 32 % (37, 27) | 52 % | 18.6 / 3.7 | 178 / 31 | 0 % / 0 % |
| mse_x100 | 28 % (27, 30) | 40 % | **1,689 / 173** | **323,251 / 2,342** | **59 % / 87 %** (s0), 54 % / 94 % (s1) |

![symlog gradients](results/plots/q1_ablation_symlog_grads.png)

* **Symlog + two-hot makes the agent insensitive to the reward scale.** Multiplying rewards by 100 leaves the world
  model's gradient norms unchanged (median 5.3 → 5.6, same maximum) and success within seed noise (82 % → 72 %; the
  x100 runs also learn fastest early: 83 % and 57 % at 5k steps). This is the property DreamerV3 claims: one set of
  hyperparameters for any reward scale.
* **Without it, the scale leaks into the gradients.** With plain MSE the world-model gradient is 3.5 × larger at the
  normal scale and 320 × larger at ×100 (largest norm 323,251); more than half of the world-model updates and nearly
  all critic updates then hit the clipping threshold, so clipping, not the loss, decides the step.
* **MSE also learns worse at the normal scale** (32 % vs 82 %, more than half of the episodes end in a collision).
  The rewards span a large range (±10 at collision or arrival, about +0.03 per step of progress, −0.005 time cost), and squared error on raw
  values is dominated by the rare large ones; two-hot in symlog space predicts both ends without one swamping
  the other.
* **The actor is protected either way:** its gradient norm is the same in all four (median 0.13–0.22) because returns
  are divided by their running 5–95 % percentile range before the actor update (`dreamer/agent.py`), the other
  DreamerV3 robustness trick; what breaks without symlog is the world model and the critic it relies on.

### 8.3 How long should the imagination horizon be?

The actor and critic train only on imagined rollouts of H steps from replayed states (main: H = 15, 1.5 s).
`h5` and `h50` change only H; 25k env steps, 2 seeds; `h200` (H = 200, 20 s) ran 2k steps only, because one
update takes 10.7 s (`results/runs/<run>/eval.csv`, `train.csv`; cost from `results/timing.json`, measured with
no other job running, 2 threads; `results/summary.json` → `horizon`):

| H | 2-D success at 25k (per seed) | success at 5k (per seed) | actor entropy (last 2.5k) | actor gradient norm | s / update (idle CPU) | extra RAM / update |
|---|---|---|---|---|---|---|
| 5 | 78 % (73, 83) | 7, 17 % | 0.5–0.9 | 0.53–0.64 | 0.33 | 177 MB |
| **15 (main)** | **82 %** (87, 83, 77) | 57, 50, 17 % | 0.6–1.4 | 0.17–0.31 | 0.46 | 200 MB |
| 50 | **90 %** (90, 90) | 60, 30 % | 1.9–2.1 | 0.07–0.15 | 0.93 | 372 MB |
| 200 | 0 % after 2k steps (1 seed) | – | 4.0 | 0.014 | 10.7 | 1,057 MB |

![horizon](results/plots/q1_ablation_horizon.png)

Collision at 25k: 18 % (H = 5), 17 % (main), 10 % (H = 50).

* **Longer imagination helped up to H = 50.** Mean success rises 78 % → 82 % → 90 % from H = 5 to 50. H = 50 is
  the only setting where both seeds agree (90 % and 90 %), and it learned fastest early (60 % and 30 % at 5k steps,
  against 7 % and 17 % for H = 5). With 30 evaluation episodes per seed (±11–15 points), the step from 15 to 50 is
  a trend, not a resolved difference. At equal env steps H = 50 also matches main's 60k result (90–93 %).
* **Why a short horizon hurts.** With H = 5 (0.5 s) the actor sees a collision or the goal only through the
  critic's bootstrap value at the end of the rollout. A long rollout lets the λ-return carry the real reward
  through the model. The H = 5 actor ends with a lower entropy on average (0.5–0.9 vs 0.6–1.4 for main), but it does not collide less (18 % vs 17 %) and its paths are less direct (SPL 0.65 vs 0.77).
* **A long horizon works despite a model that is bad at 50 steps.** The imagined LiDAR at step 50 is about 1 m off,
  worse than a mean scan (section 9 and the right panel). The actor still learned well with H = 50. Two things
  help: the λ-return weights later steps by λᵏ (0.95⁵⁰ ≈ 0.08), so most of the signal comes from the first tens of
  steps; and the actor needs reward and value, not a sharp scan. This experiment does not separate the two.
* **Cost.** One update costs 0.93 s at H = 50 against 0.46 s at H = 15 (idle CPU), so H = 50 doubles the
  training time for the same env steps. H = 200 costs 10.7 s per update and 1 GB extra RAM: 23 × main. After
  2k steps it is at 0 %, but that says nothing about H. Main has no evaluation at 2k, and at 2k every run looks the
  same: decoder loss 2.0–2.2 and actor entropy still at its initial ≈ 4.0 (main_s0 4.07, H = 5 4.05, H = 50 4.03,
  H = 200 4.02; `train.csv`). **The H = 200 run measures cost only, not quality.**
* **Answer.** Here the useful horizon is long enough for collisions and arrival to appear inside the rollout
  (H = 15–50, 1.5–5 s at walking speed), and not so long that cost explodes and the rollout leaves the region
  where the model is accurate. The paper's H = 15 is a reasonable default; H = 50 was better at twice the cost.

## 9. How good is the world model? (open-loop prediction and dreams)

**Test.** 40 episodes in held-out 2-D worlds (seeds 20000–20039, 5,031 steps, driven by main_s0's actor with
exploration noise; `results/openloop/testset/`), the same for every model. The model filters 10 real steps with the
posterior, then imagines forward with the **prior only**, fed the actions that were really taken, and its decoded
LiDAR is compared with the real scan (`scripts/openloop.py`). Two baselines that need no model, and the floor:

* *hold the last real scan* (pretend nothing changes);
* *mean scan* of the test set (knows nothing about this scene);
* *reconstruction*: the decoder with every real observation seen (posterior), the best the decoder can do.

| LiDAR mean abs error (m) at imagined step | 1 | 10 | 25 | 50 |
|---|---|---|---|---|
| main_s0 | 0.257 | 0.460 | 0.721 | 1.049 |
| main_s1 | 0.257 | 0.469 | 0.675 | 0.960 |
| main_s2 | 0.262 | 0.505 | 0.832 | 1.189 |
| baseline: hold the last real scan | 0.120 | 0.382 | 0.602 | 0.755 |
| baseline: mean scan | 0.733 | 0.732 | 0.725 | 0.730 |
| reconstruction floor (main_s0 / s1 / s2) | 0.234 / 0.237 / 0.245 | | | |

(`results/openloop/main_s*_h50.json`; 206 sequences at step 1, 128 at step 50.)

![dream frames](results/plots/q1_dream_vs_real_sim_frames.png)

*Real (blue), imagined (orange) and overlaid LiDAR, 1, 10 and 48 steps after the last real observation
(`media/q1_dream_vs_real_sim.mp4`, test episode 0).*

What this shows, honestly:

* **The decoder is coarse.** Even with every observation seen it is off by 0.23 m per sector on average: the
  32 × 32 latent plus 256-unit GRU, trained 30,000 updates, keeps the room's shape (the overlay in the first row
  follows the corridor walls) but not sharp corners or thin openings. One imagined step adds almost nothing to that
  floor (0.257 vs 0.234 m).
* **The error then compounds.** After 1 s (10 steps) it is 0.46 m, after 5 s (50 steps) about 1 m, which is
  **worse than simply holding the last scan at every horizon** and, past ~25 steps, also worse than the mean scan.
  In the dream above, the imagined scan keeps the corridor's direction for about a second and then drifts into a
  generic room shape. The goal-distance prediction compounds the same way (0.19 → 0.77 m over 50 steps, main_s0).
* **This is good enough for control.** The actor only ever trains on 15-step imagined rollouts (1.5 s), where the
  scan error is still 0.25–0.55 m (steps 1–15, `results/openloop/main_s0_h200.json`), and the reward and value
  heads only need the latent to say *closer / farther / about to hit something*, not a sharp picture; the 98 % MuJoCo success in section 7 is the evidence. A model that beats the hold-last baseline over
  long horizons would need more capacity or more data than this CPU run had; section 8.3 shows what happens when
  the actor is trained on longer imagined horizons (`results/openloop/main_s0_h200.json` extends this test to 200
  steps, where the error levels off around 1.1–1.2 m).

## 10. The real Go2

One lab session (s1, 6 Dec 2026), one operator, a single room. The dog was reached over the lab router
(WebRTC at 192.168.0.10, `common/wifi_link.py`), not over Ethernet/DDS. The operator drove with the laptop keyboard;
during autonomous runs the remote was in hand and any key in the terminal stopped the dog.

**Tools.**

* `real/record_teleop.py --link wifi --drive keyboard`: logs LiDAR, odometry and velocity at 10 Hz while a person
  drives. `real/convert_to_replay.py` turns the logs into the replay format (`training_data/real_teleop/`).
* `real/deploy.py --link wifi`: the trained actor (`main_s0`) drives; Phase 2's `SafetyLayer(real_safety_config())`
  filters every command (forward stops at a 0.40 m nose gap, slows from 0.90 m, blocks turns that would sweep into
  an obstacle). Every step goes to `results/deploy/<run>/log.jsonl`, the outcome to `summary.json`.
* `real/q1_session.py`: the guided menu used in the lab (record, run, reposition with the keyboard, sheet rows).

**Course.** Start cross S; one tape goal mark **3.0 m straight ahead of S** for every goal; the goals differ by the
obstacles: G1 none, G2 one box on the line at 1.5 m, G3 two boxes forming a ~1 m gap, G4 a chair and a bin.
Success = the dog stops with its centre within **0.35 m of the mark, measured with a tape** (odometry drifts).

### 10.1 Part A: teleop data and the world model on real data

24 recordings, 4,309 steps (7.2 min): 3 drives to the goal for each of G1–G4 and 12 wander drives around the
obstacles (`training_data/real_teleop/summary.json`). 9 of the 12 goal drives ended within 0.35 m of the goal by
odometry; no contacts.

Open-loop prediction on these real episodes, same model and settings as section 9 (`main_s0`, 10 steps of
context, then the prior only, fed the real actions; `results/openloop/main_s0_real_h50_h50.json`, 173 sequences at
step 1, 129 at step 50):

| LiDAR mean abs error (m) at imagined step | 1 | 10 | 25 | 50 |
|---|---|---|---|---|
| main_s0 on **real** episodes | 0.308 | 0.558 | 0.794 | 1.001 |
| main_s0 on held-out 2-D twin episodes (section 9) | 0.257 | 0.460 | 0.721 | 1.049 |
| real: hold the last real scan | 0.054 | 0.348 | 0.565 | 0.766 |
| real: mean scan | 0.632 | 0.633 | 0.638 | 0.657 |
| real: reconstruction floor | 0.346 | | | |

The model trained only in the 2-D twin predicts real LiDAR about 20 % worse than the twin's own LiDAR at short range and
slightly better at 50 steps. Its reconstruction floor is much higher on real data (0.35 m vs 0.23 m): the real Wi-Fi
LiDAR (an accumulated voxel map, floor removed below 10 cm) looks different from the twin's ray cast even when the
decoder sees every real scan. Holding the last scan beats the model by more than in simulation, because the real
dog moves slowly (≤0.30 m/s) and the voxel map changes little between steps.

*Action frame (fixed 7 Dec 2026).* Over Wi-Fi the dog reports its velocity already in the body frame, but
`record_teleop.py` rotated it by the odometry heading, so the logged actions were turned by up to 38° (two wander
drives by ~170°). `real/fix_wifi_action_frame.py` undid the rotation (now within 3° of the odometry velocity in all 24
logs), the episodes were re-converted and the test above re-run; before the fix the errors were 0.316 / 0.576 / 0.811 /
1.040 m. The recorder is fixed. Part B is unaffected: deploy does not use these actions.

### 10.2 Part B: DreamerV3 drives the real dog

Runs that count (aimed at the taped mark; G2–G4 with every fix of 10.3 in place; `real/lab_sheet_s1.csv`, `results/deploy/`):

| Goal | Runs | Arrived (deploy, odometry) | **Within 0.35 m (tape)** | Tape distance (m) | Time to arrive (s) | Contact | Take-over |
|---|---|---|---|---|---|---|---|
| G1, no obstacles | try1–3, 5 | 4/4 | **3/4** | 0.00, 0.37, 0.18, 0.05 | 11–12 | 0 | 0 |
| G2, box on the line | try5–8 | 4/4 | **4/4** | 0.25, 0.07, 0.30, 0.05 | 15–43 | 0 | 0 |
| G3, ~1 m gap | try1–5 | 4/5 | **4/5** | 1.0, 0.20, 0.07, 0.17, 0.00 | 12–14 | 0 | 0 |
| G4, chair + bin | try6–8 | 3/3 | **3/3** | 0.20, 0.34, 0.08 | 13–18 | 0 | 0 |
| **Total** | 16 | **15/16** | **14/16** | | | **0** | **0** |

* G1 try1–3 ran before fixes 2 and 3 (raw actor, floor not filtered); with no obstacles neither mattered. All other
  counted runs used the mirror-symmetric actor.
  G1_try2 arrived by odometry but the tape put it 0.37 m from the mark: odometry drift of a few centimetres.
* G3_try1 failed: the gap was laid ~0.2 m right of the S–goal line and an object stood in its middle. The safety
  layer stopped the dog 0.6 m short of it, and the actor never backs up (its forward command range is 0–0.30 m/s),
  so it turned in place until the 60 s limit. With the gap re-centred, 4/4.
* The safety layer changed the command on 41–78 % of steps in G2 and G4, 5–31 % in the arrived G3 runs and 0–14 %
  in G1: it shaped the paths around the obstacles, so these are results of **actor + safety layer**, as in the simulator's "with safety layer" rows.

Excluded runs (kept in `results/deploy/` and the sheet, listed in `results/deploy/NOTES.md`): G1_try4 (a person stood
in front of the dog, the safety layer held it still, the operator stopped it; it never moved), G4_try1–2 (stand-up
bug, the dog never walked), G2_try1–4 and G4_try3–5 (sent to the checklist's default goal offsets, not the taped mark,
and/or before the floor fix).

![real runs](media/q1_real_runs.png)

*Paths of the 16 counted runs in the start frame (S at the origin, x forward, y left; grid 0.5 m), from the dog's
odometry. Circle: the 0.35 m success radius around the taped mark. Red dots: steps where the safety layer changed
the command. Obstacles are not drawn (their positions were not measured); in G2 and G4 the paths bend left round
them, in G1 and G3 they stay on the line. G3_try1 is the path that stops at 1.95 m. Replays in real time, one video
per goal: `media/q1_real_G1.mp4` … `media/q1_real_G4.mp4` (with `.gif` previews; made by
`scripts/real_run_videos.py`, results in `media/q1_real_runs.json`).*

**The dog's own camera.** From G1_try5, G2_try8 and G3_try5 on, `real/deploy.py` also saves the Go2's front camera
with the step's numbers on each frame (time, goal distance and bearing, the command sent, **SAFETY** when the safety
layer changed it): `media/q1_real_dogcam_G1_try5.mp4`, `q1_real_dogcam_G2_try8.mp4`, `q1_real_dogcam_G3_try5.mp4`
(copies of `results/deploy/<run>/front.mp4`, with `.gif` previews).

![dog camera, G2 box](media/q1_real_dogcam_G2_try8.gif)

*G2_try8 from the dog's camera: the box on the line, the dog steps left round it and walks on to the mark (tape 0.05 m).*

### 10.3 What had to be fixed on the real dog

Each found from the logs during the session and fixed before the counted runs:

1. **Stand-up.** The teleop library allows only a few "safe" actions, so the stand request failed and the dog
   stayed locked; now `StopMove → StandUp → BalanceStand` with waits.
2. **One-sided avoidance.** The raw actor always strafed right round obstacles (a bias it learned in the twin).
   `deploy.py` now averages the actor with its left-right mirror (`MirrorPolicy`: mirrored LiDAR sectors, goal
   bearing, velocity and previous action, output flipped back). In the MuJoCo check it still reached 10/10 goals
   with left/right choices balanced. `--no-symmetric` gives the raw actor.
3. **Floor in the LiDAR map.** The Wi-Fi voxel map includes the floor (up to ~8 cm) and points above the dog; the
   safety layer read them as obstacles and blocked forward motion. `WifiLink` keeps only points 0.10–0.60 m above
   the floor.
4. **Goal positions.** The session helper first used the checklist's default goal offsets (e.g. G2 1 m left), not
   the single taped mark; the dog "leaned" towards a point that was not the tape. All goals are now (3.0, 0.0), and
   the Part A meta files were corrected the same way (the old value kept as `goal_fwd_left_m_helper_default`).

### 10.4 Limits seen on the real dog

* **No reverse.** The actor's forward command is 0–0.30 m/s; when the safety layer blocks forward (a wall or object
  within 0.40 m), the dog can only turn in place. A goal or gap close to an obstacle can trap it.
* **Low objects are invisible.** Below 10 cm the Wi-Fi map is floor noise, so neither the actor nor the safety
  layer sees them; one excluded run touched a low object. Low clutter must be removed from the course.
* **Small sample, one room, one session**: 16 counted runs to one goal distance (3 m). The numbers show the
  sim-trained policy transfers; they do not measure its success rate precisely.

## 11. Discussion and limitations

**What the results support.**

* The policy transfers to the real dog without any real-world training: 14/16 tape-measured arrivals on four
  courses with the safety layer, once a mirror-symmetric actor removed a one-sided bias learned in the twin
  (section 10). The real runs also showed two gaps the simulator did not: the actor cannot reverse out of a
  blocked position, and the Wi-Fi LiDAR cannot see objects under 10 cm.

* A DreamerV3 agent trained only in a cheap 2-D twin of the Go2 (60k env steps, 7.6 h per seed on one CPU core)
  drives the legged MuJoCo Go2 to goals in three buildings it never saw: 95–100 % success on the standard set and
  78–93 % on goals 4–10 m away (sections 7.2, 7.3). The twin's domain randomisation is what made this transfer
  work without any MuJoCo training; it was not ablated, so that is an engineering judgement, not a measured result.
* On short routes it matches the Phase 2 map-and-plan stack (98 % vs 95 %). On long routes it is much better
  (93 % vs 37 %), because the planner usually finds no path on its inflated map and never starts, while the learned
  policy needs no map. The planner never collides; DreamerV3 alone collides in 2–6 of 60 long episodes, and with
  the Phase 2 safety layer in front of it s0 had 0.
* The three design choices the questions ask about each matter here (section 8):
  * the categorical latent plus the GRU state is the only variant that learns reliably in 25k steps;
  * symlog and two-hot make the agent indifferent to a 100× change of the reward scale, where plain MSE lets that
    scale into the gradients;
  * a longer imagination horizon helped up to H = 50 (90 % vs 82 % at H = 15), at twice the cost per update; H = 200
    costs 23 × main per update and could not be trained to a useful point here (8.3).

**Limitations.**

* **Statistics.** Each training condition has 2–3 seeds and each 2-D evaluation 30 episodes (±15 points at 80 %);
  the MuJoCo sets have 60 episodes (±8 points at 90 %). Single-seed comparisons are flagged as hints in the text.
  Differences of a few points between seeds or variants are not resolved. The seed spread can be large (gauss: 0 %
  and 77 %).
* **Compute.** Everything is smaller than the paper (128-unit MLPs, 256 imagination starts, 25–60k env steps
  instead of 10⁵–10⁷) because the work ran on a 4-core CPU (section 5.4). The H = 200 run got 2k steps, which only
  measures its cost. The ablation ranking could change with a larger budget.
* **The world model is a coarse predictor.** Its imagined LiDAR is worse than simply holding the last scan at
  every horizon (section 9). It is still good enough for 15-step imagination and control, but it would not serve
  as a simulator or for long-horizon planning without more capacity or data.
* **Short standard episodes.** The standard MuJoCo set has a median shortest path of 1.85 m, which is why the
  harder set was added.
* **The safety layer is not a guarantee.** It missed the one standard-set collision (0 interventions in that
  episode), and on long routes it turns two successes into time-outs.
* **No real-dog results.** The deployment and teleop-recording scripts are tested only on the simulated link. The
  real run is in `real/LAB_CHECKLIST.md`, and the sim-to-real gap (real LiDAR noise, glass, people, slip) is
  unmeasured.

**What would come next.** Run the lab checklist (teleop recording to test the world model on real data, then
supervised deployment with the safety layer). Fine-tune the world model on that real data before deploying. Use a
GPU for the paper's model size and 10⁵–10⁶ env steps with 5 seeds per ablation. Train or fine-tune directly in
MuJoCo to close the remaining gait gap (MuJoCo episodes take ~20 % longer than in the twin).

## 12. Reproduce

```bash
cd Final_Exam/Q1_DreamerV3_WorldModel
python -m pytest -q tests                                              # 21 tests
python scripts/build_floor_maps.py                                     # MuJoCo scenes -> 5 cm maps
python scripts/collect_prefill.py --steps 5000 --seed 0                # 5k random steps
python scripts/ablations.py --parallel 3 --extra --threads 1           # the whole training grid (resumable)
python scripts/evaluate.py --policy dreamer --ckpt results/runs/main_s0/final.pt --tag dreamer_s0
python scripts/evaluate.py --policy planner --tag planner
python scripts/evaluate.py --policy random --tag random
python scripts/openloop.py --make-testset --ckpt results/runs/main_s0/final.pt
python scripts/openloop.py --ckpt results/runs/main_s0/final.pt --horizon 50
python scripts/make_videos.py && python scripts/dream_video.py
python scripts/make_data_readme.py --copy-replay results/runs/main_s0
python scripts/make_plots.py                                           # plots + results/summary.json
python report/build_docx.py                                            # report/Q1_report.docx
```
Every script takes `--seed` and writes its configuration next to its results.

## 13. References

1. D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap, "Mastering diverse control tasks through world models," *Nature*
   640, 2025 (arXiv:2301.04104, DreamerV3). Reference code: https://github.com/danijar/dreamerv3
2. D. Hafner et al., "Mastering Atari with discrete world models" (DreamerV2), ICLR 2021.
3. The Go2 simulation, Phase 2 navigation stack and real-robot session: https://github.com/CDJ7/Unitree-Dog-Claude-Dog-
