# Q2: Language-instructed navigation to objects with a VLA (SmolVLA) on the Unitree Go2

> **Status:** sections 1–6 and 9–12 describe what is built and tested; **sections 7–8 (results) are written once
> the demos, the fine-tune and the evaluation finish** (progress in [`../STATUS.md`](../STATUS.md)). Every number
> comes from a file a script wrote, named next to it.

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

*Pending.*

## 8. Discussion: what the VLA learned, failure modes

*Pending.*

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
# CPU (short):
python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only_cpu --steps 1500 --batch-size 4 --threads 4
# GPU (full):
python scripts/train_smolvla.py --dataset go2_vla_nav_sim --name sim_only --steps 20000 --batch-size 64 --device cuda
CK=results/train/sim_only/checkpoints/last/pretrained_model
python scripts/evaluate.py --policy expert --split test_scene
python scripts/evaluate.py --policy vla --ckpt $CK --tag sim_only --split test_scene
python scripts/evaluate.py --policy vla --ckpt $CK --tag sim_only_blank --instruction blank --split test_scene
python scripts/evaluate.py --policy vla --ckpt $CK --tag sim_only_shuffled --instruction shuffled --split test_scene
python report/build_docx.py
```

## 12. References

1. M. Shukor et al., "SmolVLA: A vision-language-action model for affordable and efficient robotics," 2025
   (arXiv:2506.01844). Model: https://huggingface.co/lerobot/smolvla_base
2. LeRobot: https://github.com/huggingface/lerobot (v0.7.0)
3. A.-C. Cheng et al., "NaVILA: Legged robot vision-language-action model for navigation," 2024 (arXiv:2412.04453).
4. The Go2 simulation, Phase 2 navigation stack and real-robot session: https://github.com/CDJ7/Unitree-Dog-Claude-Dog-
