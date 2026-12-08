# Q2: Language-instructed navigation to objects with a VLA (SmolVLA) on the Unitree Go2

> **Status:** simulation pipeline complete (sections 3-8, CPU fine-tunes); GPU fine-tunes and real-dog runs done
> 6-8 Dec 2026 (section 9). On the real Go2 the VLA alone did not reach its targets; **with YOLO-World detection
> guiding it (from the dog repo's Phase 2), 4 / 6 runs succeeded by tape** (black backpack 2/2, blue bin 2/2,
> red box 0/2). Every number comes from a file a script wrote, named next to it.

> **YouTube video (Q2, real Go2 runs):** https://youtu.be/aSE-5tgRA6g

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
├── vla/           policy.py (SmolVLA as a 10 Hz controller: chunking, image prep, clamping, latency, planned chunk),
│                  target_detector.py (YOLO-World target + bearing, LiDAR range)
├── real/          record_demos.py (sensors only), deploy.py (VLA + detector + safety layer), deploy_gui.py,
│                  part_b.py (guided lab runs), fix_wifi_action_frame.py, lab_sheet_s1.csv, LAB_CHECKLIST.md
├── training_data/ raw_sim/<split>/, raw_real/, lerobot/, README.md, plots/
├── results/       train/<run>/, eval/<tag>_<split>.json, videos/, deploy/<run>/ (real runs: log, front.mp4, gui.mp4;
│                  NOTES.md), deploy/partb_sim_real_v3_det.mp4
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

### 9.1 Setup

* Link: Wi-Fi (WebRTC) to the Go2 at 192.168.0.10 (`../common/wifi_link.py`, importing the dog repo; the dog repo
  is never edited). Front camera 1280 x 720, odometry, LiDAR voxel map, `Move` commands at 10 Hz with a deadman.
* Room layout L2 with four objects: **red box** (a red drawer unit on a wooden cabinet), **black backpack**,
  **blue bin**, and a vacuum (black with a red lid, first called "red vacuum", later relabelled "black vacuum").
* Real demonstrations: 46 driven with the laptop keyboard (`real/record_demos.py`): 35 for training
  (`raw_real/real_train`), 11 held out (`raw_real/real_test`).
* Safety on every command: Phase 2's safety layer (stops forward motion at a 0.40 m nose gap, slows from 0.90 m);
  the remote, any key in the terminal and SPACE/ESC in the operator window stop the dog.

### 9.2 Models

| model | data | steps (batch 32, RTX 4000 Ada) | final loss | file |
|---|---|---|---|---|
| `sim_only_gpu` | simulator demos | 20,000 from `smolvla_base` (5.6 h) | 0.085 | `results/train/sim_only_gpu/done.json` |
| `sim_real_v2_gpu` | sim + real_train x3 (action frame fixed) | 4,000 from `sim_only_gpu` (67 min) | 0.547 | `results/train/sim_real_v2_gpu/done.json` |
| `sim_real_v3_gpu` | real_train, vacuum relabelled "black vacuum" | 1,000 from `sim_real_v2_gpu` (17 min) | 0.728 | `results/train/sim_real_v3_gpu/done.json` |

The first sim+real model (`sim_real_gpu`) was trained on real demos with a wrong action frame: over WebRTC the dog's
velocity is already in the body frame, but the recorder rotated it by the heading again, so every real action
pointed the wrong way (on the dog it commanded reverse-left). `real/fix_wifi_action_frame.py` corrected all 46 demos
(they now agree with the odometry within 0-2 deg) and `sim_real_v2` was retrained. The GPU models were **not**
evaluated closed-loop in the simulator (no time left; `~/q2_overnight_eval.sh` is ready), so section 7's
simulator numbers are for the CPU fine-tunes only.

### 9.3 Offline check on the 11 held-out real demos

Every 10th frame, the model's predicted command against the operator's (`scripts/offline_actions.py --real`;
`results/eval/offline_actions_real_test_old_models.json`, `..._sim_real_v3.json`):

| model | mae vx (m/s) | mae wz (rad/s) | turn direction right | walk direction within 45 deg |
|---|---|---|---|---|
| sim_only_gpu | 0.108 | 0.189 | 47 % | 87 % |
| sim_real_gpu (wrong action frame) | 0.122 | 0.363 | 67 % | 74 % |
| sim_real_v2_gpu | 0.060 | 0.295 | 69 % | 90 % |
| sim_real_v3_gpu | 0.067 | 0.298 | 72 % | 91 % |
| baseline: repeat the previous command | 0.031 | 0.082 | 78 % | 92 % |
| baseline: stand still | 0.174 | 0.125 | 0 % | 0 % |

Real demos improve the forward speed and turn direction over the sim-only model, but every model is beaten by
"repeat the previous command" (the previous command is part of the state: the copycat problem of section 8) and the
turn rate error is larger than standing still: the model over-turns.

### 9.4 The VLA alone on the dog

Runs with the VLA alone (`--detector off`) did not reach their targets. `L2_sim_real_v2_00` "go to the red box" walked
under a table to a suitcase and overshot by 0.9 m; `L2_sim_real_v2_01` "walk to the black backpack" (backpack to
the dog's right) walked 6.7 m mostly straight ahead and then right, nowhere near it. Four further runs were invalid
and are documented, not counted (`results/deploy/NOTES.md`): the wrong action frame, LiDAR "ghost" points at
0.53-0.58 m that blocked the safety layer (ceiling lowered to 0.50 m), the Go2's gait dead zone (commands of
0.10-0.16 m/s hardly move it; forward commands are now mapped onto 0.20-0.30 m/s), and that speed compensation not
reaching the dog (fixed). The dog's built-in obstacle avoidance had also been on in all of them (now switched off
for each run and restored after).

### 9.5 Detector-guided VLA

`vla/target_detector.py` uses **YOLO-World** (`yolov8s-worldv2`, from the dog repo's Phase 2 POI detector) with the
room's object names as text classes on the full-resolution camera image (9-11 ms per frame). In `real/deploy.py
--detector guide`:

* target seen (or seen < 3 s ago): its bearing steers (wz = 1.2 x bearing; turn on the spot first if > 25 deg), the
  forward speed is the VLA's, at least 0.26 m/s;
* **arrived** when the LiDAR return along the bearing is within 0.70 m of the nose, or when the safety layer holds
  the dog with the target centred and the image agrees it is close; **blocked** when the LiDAR is close but the
  target's foot in the image is far (something else in the way);
* target not seen: the VLA drives; after 4 s the dog turns in place to look, one full turn at most, then
  "target not found".

How well the detector finds each object (last 40 % of the real demos, confidence 0.2): blue bin 87 %, black backpack
50-66 %, red box 0 % as "red box" but 30 % as **"red storage box"** (the alias used), the vacuum 0-2 % under every
name tried, so the vacuum was **removed from the real runs** (it stays in the simulator and the training data).
Checked in the simulator with a ground-truth stand-in for the detector (YOLO-World does not fire on the simulator's
flat-coloured shapes): the run's "arrived"/"blocked" verdict agreed with the simulator's success in 8 / 8 episodes.

### 9.6 Part B results (model `sim_real_v3_gpu` + detector, 8 Dec 2026)

Success = the dog stopped with its nose within 0.75 m of the instructed object, measured with a tape
(`real/lab_sheet_s1.csv`):

| run | instruction | phrasing | printed result | nose to target | success |
|---|---|---|---|---|---|
| L2_sim_real_v3_det_00 | go to the red box | training | time limit | 1.5 m | no |
| L2_sim_real_v3_det_01 | walk to the black backpack | training | time limit | 0.75 m | **yes** |
| L2_sim_real_v3_det_03 | go to the blue bin and stop | training | time limit | 0.70 m | **yes** |
| L2_sim_real_v3_det_10 | please approach the black backpack | held out | arrived | 0.70 m | **yes** |
| L2_sim_real_v3_det_12 | stop next to the blue bin | held out | arrived (safety stop, target centred) | 0.70 m | **yes** |
| L2_sim_real_v3_det_13 | please approach the red box | held out | arrived after 0.6 s (false) | - | no |

**4 / 6 successes**: black backpack 2/2, blue bin 2/2, red box 0/2; 2/3 with training phrasings, 2/3 with held-out
phrasings. No contact, no wrong object, no take-over. Runs 00-03 reached their final positions but did not end
themselves: the safety layer slowed the dog below the Go2's gait dead zone about 0.7 m from the target, where it
stood until the time limit; from run 10 the arrival distance (0.45 -> 0.70 m), the minimum forward speed
(0.20 -> 0.26 m/s) and a stall check were changed, and runs 10 and 12 ended "arrived" on their own.

Failures: in run 00 the red box was detected but the dog did not walk at the 0.20 m/s then sent (stopped 1.5 m
away). Run 13 is a false "arrived": 0.6 s after the start the LiDAR return along the red box's bearing was 0.12 m
from the nose (something beside the dog, not the box 2+ m away); the image cross-check cannot veto it because the
red box sits on a cabinet above the camera's horizon. Not fixed (no lab time left): ignore arrivals in the first
seconds, or require the box to be large in the image.

What this shows: the language part (which object) comes from the instruction through the detector's text classes
and the VLA; the reliable reaching on the real dog came from the detector + LiDAR, not from the VLA's own
commands. Six runs are too few for a success rate with a useful confidence interval.

### 9.7 Operator window and video

`real/deploy_gui.py` shows, live and recorded to each run's `gui.mp4`: the camera with the detector's boxes and the
target bearing; a top-down LiDAR view with the safety lines, the **VLA's planned path** (the rest of its 50-step
action chunk, integrated), the controller's command, the command actually sent and the target; and the mission,
mode, every command stage, the VLA's state input, safety distances and latencies. Keys: SPACE/ESC stop, W/S/A/D/Q/E
take over. `--dry-run` runs everything on the dog with a view-only link (no motion command can be sent).

**Video of the six Part B runs** (title card per run with the instruction, result and tape measurement, then the
operator window at 2x): `results/deploy/partb_sim_real_v3_det.mp4` (`scripts/make_partb_video.py`).

## 10. Limitations known in advance

* Sim-to-real gap in appearance: MuJoCo renders flat-shaded objects; real boxes have texture, real light differs.
  Colour jitter and random lights help only partly; real demos (sim + real fine-tune) are the planned fix.
* A short CPU fine-tune is far from the paper's training budget.
* The expert stops at a fixed distance and faces the object; the VLA can only be as precise as its demonstrations.
* Found on the real dog (section 9): the VLA copies its previous command more than it reads the image; the
  detector finds only three of the four objects; the red box (above the camera's horizon) has no image distance
  check; six real runs are a small sample; the GPU models have no closed-loop simulator evaluation yet.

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
# real dog (operator with the remote; Claude never runs these):
python real/fix_wifi_action_frame.py --check
python real/deploy.py --link wifi --dry-run --ckpt <ckpt> --device cuda --no-stop-think \
    --instruction "go to the blue bin" --target "blue bin" --objects "red box" "black backpack" "blue bin"
python real/part_b.py --ckpt results/train/sim_real_v3_gpu/checkpoints/last/pretrained_model --tag sim_real_v3_det \
    --quick --objects "red box" "black backpack" "blue bin"
python scripts/offline_actions.py --real --split real_test --episodes 11 --every 10 --device cuda --ckpt <ckpt>
python scripts/make_partb_video.py --tag sim_real_v3_det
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
