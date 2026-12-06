# Q2: Language-instructed navigation to objects with a VLA (SmolVLA) on the Unitree Go2

> **Status:** simulation work complete (CPU only). Result: the pipeline works end to end, but the CPU fine-tune (1,500
> steps) is far too short: 2 / 70 closed-loop successes (section 7). Real-dog runs need a lab session; a useful model
> needs a GPU run. Every number comes from a file a script wrote, named next to it.

## 0. Summary

The Go2 gets an instruction such as *"go to the red box"* and must walk to that object and stop in front of it,
among 3–5 objects of which several share its colour or type. A pretrained vision-language-action model,
**SmolVLA** (`lerobot/smolvla_base`, 450 M parameters: SmolVLM2 vision-language backbone + a 100 M flow-matching
action expert), is fine-tuned with **LeRobot 0.7.0** on expert demonstrations collected in the MuJoCo Go2
simulator, and evaluated closed-loop in the simulator on held-out object placements, held-out phrasings and
held-out buildings, against the expert itself and against the same model with a blank or a shuffled instruction
(does it read the language?). The same code path drives the real dog (`real/deploy.py`), behind Phase 2's LiDAR
safety layer.

## 1. The task

| Item | Choice |
|---|---|
| Input | front-camera RGB (320 × 240), state (measured body velocity + previous command, 6 numbers), the instruction |
| Output | velocity command [vx, vy, wz] at 10 Hz, clamped to vx −0.1…0.3 m/s, vy ±0.15 m/s, wz ±0.5 rad/s |
| Objects | boxes (red, blue, green, yellow), chairs (black, brown, blue), an orange traffic cone, trash cans (grey, black, green) |
| Success | the robot stops with its centre **≤ 0.75 m from the target's edge** (about a 0.4 m nose gap) **facing it**: of the objects within ±35° of its heading, the target is the closest. Secondary, stricter: `success_nearest` (the target is also the nearest object in any direction) |
| Wrong object | it stops facing a different object ≤ 0.75 m away |
| Episode end | the policy holds still for 1 s (10 ticks), a collision, or 60 s |

## 2. Design: why a VLA, and the two-level (NaVILA-style) split

NaVILA (Cheng et al., 2024) runs a VLA at a low rate to output *mid-level* actions ("move forward 75 cm", "turn
left 30°") and a separate locomotion policy turns them into joint commands. The Go2 already has that low level:
its built-in locomotion controller (sim: the RL policy of the MuJoCo Go2; real: SportClient `Move(vx, vy, wz)`).
So here the VLA is the **high level**, producing body-velocity commands, and the dog's own controller is the low level:

```
instruction + front camera + state ──► SmolVLA (chunk of 50 commands = 5 s) ──► execute 10 (1 s), re-plan
                                                                    │
                     LiDAR ──► Phase 2 SafetyLayer (stop at 0.40 m nose gap) ──► Go2 velocity controller
```

The chunk is re-planned every second (receding horizon; `--n-action-steps 10`), so a wrong first guess
(e.g. turning the wrong way) is corrected within a second. The LiDAR safety layer is outside the learned model and
always has the last word: the VLA chooses *where to go*, the geometry-based layer guarantees *not to hit*.

## 3. Data

Full description, counts and plots: [`training_data/README.md`](training_data/README.md).

| Set | How | Use |
|---|---|---|
| `raw_sim/train` | expert demos in 3 training buildings, random objects / starts / lighting / colour jitter | fine-tuning |
| `raw_sim/val` | same buildings, new seeds | checkpoint choice |
| `raw_sim/test_place` | same buildings, new placements | test: generalisation to placements |
| `raw_sim/test_phrase` | same buildings, new placements, **held-out phrasings** ("please approach the …") | test: language generalisation |
| `raw_sim/test_scene` | **held-out buildings** (`csi_office`, `scenesmith_house_186`) | test: scene generalisation |
| `raw_real/real_train`, `real_test` | real demos driven with the Unitree remote (`real/record_demos.py`, sensors only) | sim+real fine-tune, real test (**lab session needed**) |

**The expert** (`envs/vla_scene.py: run_expert`) is Phase 2's navigation stack (`Navigator`: occupancy grid seeded
with the building's static map, cost-field planner, pure pursuit, safety layer) given the target's **true**
position: it walks to the closest free point 0.55 m from the target's edge, turns to face it, creeps to 0.60 m and
holds still for 0.8 s. The VLA never sees the target position; it must find the object from pixels and words.

**Domain randomisation** per episode: building, 3–5 objects at random free places (≥ 1.2 m apart, scale ±10 %,
yaw), object colour jitter (±12 % per channel), an extra light with random direction and brightness, random start
pose 2–7 m from the target (sometimes facing away: the "turn around and …" instructions).

**Conversion** (`scripts/to_lerobot.py`): successful, collision-free expert episodes → LeRobotDataset v3.0
(`observation.images.front` video, `observation.state` (6), `action` (3), `task` = the instruction, 10 fps).

**Why "facing" and not "nearest".** The first definition required the target to be the nearest object. Objects are
placed ≥ 1.2 m apart (centre to centre), so a dog standing 0.6 m in front of the target can have a neighbour just
as close at its side: the expert itself then "failed" in 22 of the first 140 training demos although it was standing
in front of the right object, facing it. The definition was changed before any VLA was evaluated, is applied
identically to every policy, and the strict version is still reported (`success_nearest`). Recorded demos are
re-scored from their final pose by `scripts/rescore_demos.py` (the original outcome is kept in each `meta.json`).

## 4. Model and fine-tuning

| Item | Value |
|---|---|
| Base model | `lerobot/smolvla_base` (SmolVLM2-500M backbone cut to 16 layers + action expert), 450 M parameters |
| Trained | the action expert and its input / output projections, **99.9 M of 450 M parameters** (vision encoder and language model frozen; SmolVLA defaults `freeze_vision_encoder`, `train_expert_only`; count printed by `lerobot-train`) |
| Inputs | camera → `observation.images.camera1` (rename map), resized with padding to 512 × 512; the two other camera slots are masked as empty; state padded to 32; instruction tokenised (≤ 48 tokens) |
| Output | a chunk of 50 actions (padded to 32 dims; the first 3 used), flow matching, 10 denoising steps |
| Normalisation | state and action: mean / std of the training set |
| Optimiser | AdamW (β 0.9 / 0.95), LR 1e-4, gradient clip 10, cosine decay to 2.5e-6 with 1,000 warm-up steps over 30,000 steps (SmolVLA preset; LeRobot scales warm-up and decay down when the run is shorter) |
| Software | LeRobot 0.7.0, transformers 5.22.2, torch 2.15 (`../requirements_vla.txt`) |

`scripts/train_smolvla.py` wraps `lerobot-train` and logs loss, gradient norm and step time to
`results/train/<run>/train.csv`.

**Compute.** The cloud container has 4 CPU cores and no GPU. Smoke tests showed that a training step costs seconds
on a CPU and a chunk prediction several seconds; the measured values (step time per batch size, prediction
latency) are written to `results/train/timing_cpu.json` and the training logs, and quoted from there in section 7.
A full fine-tune (the SmolVLA paper fine-tunes for ~20k steps at batch 64) is a GPU job; here a short CPU
fine-tune proves the pipeline and gives a first measured result, and the exact GPU command is in section 11.

## 5. Evaluation protocol (`scripts/evaluate.py`)

The same deterministic episode specs as the expert's demos of each split (so the expert row and the VLA rows are
measured on identical scenes, objects and starts). Closed loop in MuJoCo through the real dog's code path,
Phase 2's safety layer on (as on the dog). Metrics per episode:

| Metric | Definition |
|---|---|
| success | stopped ≤ 0.75 m from the target's edge, facing it (closest object within ±35° of the heading) |
| success_nearest | stricter: the target is also the nearest object in any direction |
| wrong-object rate | stopped facing another object ≤ 0.75 m away |
| SPL | success × L* / max(L, L*), L* = geodesic length from the start to the closest valid stop point, L = path walked |
| collisions | any MuJoCo contact between the robot body and the scene / objects |
| interventions | control ticks where the safety layer changed the VLA's command |
| latency | wall time of a chunk prediction and mean per control tick |

Baselines and controls:

| Row | What it measures |
|---|---|
| expert (privileged planner, knows the target position) | upper reference |
| VLA, normal instruction | the result |
| VLA, **blank** instruction ("") | how much comes from the language (vs heading for the nearest object) |
| VLA, **shuffled** instruction (another episode's) | whether it follows the words (success on the true target should drop) |
| VLA sim-only vs sim + real data | the value of real demos (**after a lab session**) |

## 6. Folder layout

```
Q2_VLA_Navigation/
├── envs/          objects.py (objects, colours, instruction templates, splits), vla_scene.py (scenes, expert, recorder, outcome)
├── scripts/       collect_sim_demos.py, to_lerobot.py, train_smolvla.py, evaluate.py, make_data_readme.py
├── vla/           policy.py (SmolVLA as a 10 Hz controller: chunking, image prep, clamping, latency)
├── real/          record_demos.py (sensors only), deploy.py (VLA + safety layer), LAB_CHECKLIST.md
├── training_data/ raw_sim/<split>/, raw_real/, lerobot/, README.md, plots/
├── results/       train/<run>/, eval/<tag>_<split>.json, videos/
├── media/         YOUTUBE.md
├── report/        build_docx.py -> Q2_report.docx
└── tests/         pytest (instructions / splits, action clamping, observation building, dataset conversion)
```

## 7. Results

### 7.1 Data and the expert

| Split | episodes | frames (10 Hz) | buildings | expert success | expert collisions |
|---|---|---|---|---|---|
| train | 300 | 52,968 (88 min) | csi_simple_room, csi_apartment, scenesmith_house_185 (100 each) | 95.3 % | 0 |
| val | 30 | 4,896 | same three | 90 % | 0 |
| test_place | 30 | 4,917 | same three, new placements | 93 % | 0 |
| test_phrase | 30 | 5,604 | same three, held-out phrasings | 100 % | 0 |
| test_scene | 30 | 4,895 | **held-out** csi_office, scenesmith_house_186 (15 each) | 60 % | 0 |

(`training_data/stats.json`, `results/eval/expert_<split>.json`.) The LeRobot dataset keeps the successful,
collision-free training demos: **286 episodes, 48,118 frames** (`training_data/lerobot/go2_vla_nav_sim.summary.json`);
93 distinct instructions; in 121 of the 300 the target starts behind the dog.

**The expert is not perfect on the held-out buildings, and that is a property of the expert, not of the task.** All
12 of its test_scene failures are in `scenesmith_house_186` (3 of 15 succeed there; csi_office 15 of 15). Re-running
the expert with its verbose log (same specs) shows the causes: in **10 of the 12** Phase 2's Navigator reports
"no path" on all three planning attempts (its inflated occupancy grid closes a passage that the episode sampler's
geodesic uses; the same planner symptom as in Q1), so the expert barely moves (< 0.9 m); in #15 it reaches 0.25 m
from the target's edge but ends 54° off its heading (the facing test needs ±35°); #7 fails without a "no path"
message (3.9 m short; not investigated further). The VLA rows below are
therefore reported on all 30 test_scene episodes **and** on the 18 the expert solves.

### 7.2 Cost of SmolVLA on this CPU

| | value | source |
|---|---|---|
| training step, batch 4 / 8 | 12.98 s / 24.32 s (0.31 / 0.33 samples/s) | `results/train/timing_cpu.json` (2 threads, load ≈ 7) |
| one chunk prediction (50 actions) | 4.99 s mean, 5.15 s max | same |
| 500 steps, batch 8 | 2.7 h (9,833 s) | `results/train/sim_only_cpu/done.json` |

At 0.33 samples/s a single pass over the 48,118 training frames would take about 40 h; the SmolVLA paper's
fine-tunes (~20k steps at batch 64, 1.3 M samples) are about 1,000 × more than the CPU runs here. The CPU runs are
therefore a test of the pipeline and a first data point, not a converged model. A chunk takes 5 s or more, so on a CPU
the dog must stop and think between chunks (section 9).

### 7.3 First fine-tune: 500 steps (4,000 samples, 8 % of one epoch)

`results/train/sim_only_cpu/` (loss 0.394 at step 500). Diagnostic closed-loop run on 4 episodes of test_scene and
4 of train (600-step limit; `results/eval/sim_only_<split>.json`):

| split | success | final distance to target edge | safety-layer interventions / episode | chunk latency |
|---|---|---|---|---|
| test_scene (4) | 0 / 4 | 3.0–4.4 m | 420 | 7.1 s |
| train (4) | 0 / 4 | 0.9–2.5 m | 415 | 18.4 s (the CPU was shared with a second evaluation) |

All 8 episodes run to the time limit. The dog walks (2.0–8.3 m per episode) but does not stop at the target, and the
safety layer changes its command on about 70 % of the ticks: the model has learned "walk forward", not yet
"find the named object and stop". This is the expected result of 8 % of one epoch and is reported as a diagnostic.

### 7.4 Continued fine-tune: 1,500 steps in total (12,000 samples, 25 % of one epoch)

`sim_only_cpu2` continues from the 500-step weights for 1,000 steps (batch 8, fresh optimiser and LR schedule; 6.4 h,
loss 0.322 at the end: `results/train/sim_only_cpu2/done.json`, `train.csv`). Closed loop, safety layer on, 400-tick
(40 s) limit; the expert needs 16 s on average (`results/eval/sim2*_<split>.json`):

| Policy / split | episodes | success | wrong object | collision | final distance to target edge (mean) | interventions / ep (of 400 ticks) |
|---|---|---|---|---|---|---|
| expert, test_scene | 30 | 60 % | 3 % | 0 % | 1.79 m | – |
| expert, test_place / test_phrase / val | 30 each | 93 % / 100 % / 90 % | 0 % | 0 % | 0.73 / 0.61 / 0.81 m | – |
| **SmolVLA 1.5k, test_scene** (held-out buildings) | 20 | **0 %** | 10 % | 0 % | 3.31 m | 283 |
| … only the 12 episodes the expert solves | 12 | 0 % | | | 3.11 m | |
| SmolVLA 1.5k, train (memorisation check) | 10 | 0 % | 20 % | 0 % | 2.42 m | 317 |
| SmolVLA 1.5k, test_place | 10 | 10 % | 10 % | 0 % | 2.86 m | 277 |
| SmolVLA 1.5k, test_phrase | 10 | 10 % | 0 % | 0 % | 1.97 m | 317 |
| SmolVLA 1.5k, test_scene, **blank** instruction | 10 | 0 % | 0 % | 0 % | 3.50 m | 253 |
| SmolVLA 1.5k, test_scene, **shuffled** instruction | 10 | 0 % | 0 % | 0 % | 2.95 m | 264 |

**2 successes in 70 episodes** (test_place #3 "turn around and stop at the black chair", test_phrase #1 "make your
way to the blue chair"; both ended 0.72–0.73 m from the edge, just inside the 0.75 m threshold, and neither stopped
on its own: all 70 episodes ran to the 40 s limit). No collisions: the safety layer changed the command on about
70 % of the ticks. With 0–10 % success the blank / shuffled controls cannot show whether the model uses the
language (same-episode comparison, first 10 test_scene episodes: final distance 3.18 m normal, 3.50 m blank,
2.95 m shuffled: no difference at this sample size).

**The successes are not robust.** Re-running test_place #3 alone (same weights and seed, but the flow-matching noise
draws differ because the earlier episodes of the split no longer precede it; `results/eval/sim2_clip_test_place.json`)
ended 0.32 m from the black chair's edge but turned 106° away from it, facing the blue chair: a failure.

Chunk latency: 3.0 s when the evaluation ran alone (test_scene #10–19), 8–16 s when it shared the 4 cores with a
second evaluation and the Q1 runs.

### 7.5 Offline: does it predict the expert's command?

`scripts/offline_actions.py`: on every 15th frame of 6 demos, the model gets the recorded image, state and
instruction and its first predicted command is compared with the expert's (`results/eval/offline_actions_<split>.json`).

| | val: MAE vx (m/s) | val: MAE wz (rad/s) | val: turns the right way | train: MAE vx | train: MAE wz | train: right way |
|---|---|---|---|---|---|---|
| zero command | 0.121 | 0.300 | 0 % | 0.172 | 0.174 | 0 % |
| mean training command | 0.121 | 0.300 | 73 % | 0.114 | 0.174 | 81 % |
| **repeat the previous command** (it is in the state input) | **0.009** | **0.056** | 88 % | **0.017** | **0.066** | 81 % |
| SmolVLA 500 steps | 0.042 | 0.084 | 92 % | 0.034 | 0.086 | 94 % |
| SmolVLA 1,500 steps | 0.024 | 0.067 | **94 %** | 0.029 | 0.076 | **97 %** |

(73 val frames, 52 of them turning; 64 train frames, 31 turning. "Turns the right way": frames where the expert turns
faster than 0.1 rad/s.)

Training helps offline (every error drops from 500 to 1,500 steps), and the model is far better than a constant
command. **But simply repeating the previous command is better still**, except on the turn direction, where the model
is ahead (94 % vs 88 %). At 10 Hz the expert's command changes little from one tick to the next, so the previous
command, which the state contains, nearly gives the answer. This is the "copycat" shortcut of behaviour cloning
with action history (Wen et al., 2020; de Haan et al., 2019). It fits the closed-loop behaviour: a policy that
continues what it was doing never decides to stop.

### 7.6 Videos

`media/` (YouTube links in `media/YOUTUBE.md`): `expert_demos.mp4` (4 expert demonstrations), `vla_test_scene.mp4`
(the 1.5k model on test_scene #0–2), `vla_test_scene_blank.mp4` (blank instruction, test_scene #0), `vla_test_place_ep3_rerun.mp4` (the re-run of
the test_place success, which fails). Each shows the
front camera the model sees next to a top-down map with the target ringed.

## 8. Discussion: what the VLA learned, failure modes

* **The pipeline works end to end; the model is not trained enough to do the task.** Data collection, conversion to
  LeRobot, fine-tuning SmolVLA, closed-loop evaluation behind the safety layer and the real-dog deploy script are
  all exercised. The model, after 12,000 samples (25 % of one pass over the data, about 1 % of the SmolVLA paper's
  fine-tuning budget), succeeds in 2 of 70 episodes. This is a statement about this training budget, not about
  SmolVLA.
* **What it does learn:** to walk and turn in the expert's style, and offline its turn direction is right 94–97 % of
  the time. What it does not learn: when to stop. Every episode ran to the time limit.
* **Why closed loop is so much worse than offline:** two known effects, both visible here. (1) Copycat: the state
  contains the previous command, and repeating it scores better offline than the model (7.5), so a short fine-tune
  can lean on it; in closed loop the dog then keeps doing what it did. (2) Covariate shift: the demos are clean
  expert trajectories; once the dog drifts towards a wall, the safety layer slows it (about 70 % of ticks) and the
  images look unlike anything in the training data, with no demonstrations of recovering.
* **Language:** with ~0 % success the blank and shuffled controls are inconclusive (7.4). They are built and should
  be rerun with a trained model.
* **Safety:** 0 collisions in 70 episodes despite a poor policy: the separation of a learned high level and a
  geometric safety layer does what it is meant to do.
* **The expert is the ceiling.** Phase 2's planner fails 10 of the 15 scenesmith_house_186 episodes ("no path"), so
  test_scene is partly limited by the expert itself, and demonstrations from that kind of building would be missing
  if it were a training building.

**What would most likely fix it, in order:** (1) train on a GPU for the planned budget (20k steps at batch 64:
`scripts/train_smolvla.py --steps 20000 --batch-size 64 --device cuda`); (2) remove the previous command from the
state (or add noise to it) to break the copycat shortcut; (3) add recovery data (DAgger: run the model, let the expert
label the states it visits), so the model sees off-course images; (4) only then compare blank / shuffled
instructions and add real demos.

## 9. The real Go2

* `real/record_demos.py` records demonstrations while the operator drives with the remote (no motion commands are
  sent). Real frames are centre-cropped from 16:9 to 4:3 and resized to the sim's 320 × 240.
* `real/deploy.py` runs the fine-tuned model on the dog with the safety layer and the operator stops (any key, the
  remote). With a CPU it uses **stop-and-think**: the dog stands still while a new chunk is computed (several seconds on a CPU,
  see section 7); with a GPU, `--device cuda --no-stop-think`. Tested only in simulation (`--link sim`).
* **Real-dog results: none yet** (`real/LAB_CHECKLIST.md` lists the session).

## 10. Limitations known in advance

* Sim-to-real gap in appearance: MuJoCo renders flat-shaded objects; real boxes have texture, real light differs.
  Colour jitter and random lights help only partly; real demos (sim + real fine-tune) are the planned fix.
* A short CPU fine-tune is far from the paper's training budget.
* The expert stops at a fixed distance and faces the object; the VLA can only be as precise as its demonstrations.

## 11. Reproduce

```bash
cd Final_Exam/Q2_VLA_Navigation            # in the LeRobot venv (../requirements_vla.txt)
python -m pytest -q tests
python scripts/collect_sim_demos.py --split train --episodes 300
for s in val test_place test_phrase test_scene; do python scripts/collect_sim_demos.py --split $s --episodes 30; done
python scripts/to_lerobot.py --name go2_vla_nav_sim --splits train
python scripts/make_data_readme.py
# CPU (what was run here: 500 steps, then 1,000 more from those weights):
python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only_cpu --steps 500 --batch-size 8 --threads 2
python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only_cpu2 --steps 1000 --batch-size 8 --threads 2 \
    --init results/train/sim_only_cpu/checkpoints/last/pretrained_model
# GPU (full):
python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only --steps 20000 --batch-size 64 --device cuda
CK=results/train/sim_only/checkpoints/last/pretrained_model
python scripts/evaluate.py --policy expert --split test_scene
python scripts/evaluate.py --policy vla --ckpt $CK --tag sim_only --split test_scene
python scripts/evaluate.py --policy vla --ckpt $CK --tag sim_only_blank --instruction blank --split test_scene
python scripts/evaluate.py --policy vla --ckpt $CK --tag sim_only_shuffled --instruction shuffled --split test_scene
python scripts/evaluate.py --policy vla --ckpt $CK --tag sim_only --split test_scene --max-steps 400 --video 3   # as run here
python scripts/offline_actions.py --ckpt $CK --split val --episodes 6 --every 15
python scripts/make_videos.py eval --tag sim_only --split test_scene --name vla_test_scene
python report/build_docx.py --render
```

Checkpoints (~1.3 GB each) are not in git (`.gitignore`); to share them, upload `results/train/<run>/checkpoints/last/pretrained_model`
to the Hugging Face Hub (needs your OK and account).

## 12. References

1. M. Shukor et al., "SmolVLA: A vision-language-action model for affordable and efficient robotics," 2025
   (arXiv:2506.01844). Model: https://huggingface.co/lerobot/smolvla_base
2. LeRobot: https://github.com/huggingface/lerobot (v0.7.0)
3. A.-C. Cheng et al., "NaVILA: Legged robot vision-language-action model for navigation," 2024 (arXiv:2412.04453).
4. The Go2 simulation, Phase 2 navigation stack and real-robot session: https://github.com/CDJ7/Unitree-Dog-Claude-Dog-
5. C. Wen, J. Lin, T. Darrell, D. Jayaraman, Y. Gao, "Fighting copycat agents in behavioral cloning from observation histories," NeurIPS 2020.
6. P. de Haan, D. Jayaraman, S. Levine, "Causal confusion in imitation learning," NeurIPS 2019.
7. S. Ross, G. Gordon, D. Bagnell, "A reduction of imitation learning and structured prediction to no-regret online learning" (DAgger), AISTATS 2011.
