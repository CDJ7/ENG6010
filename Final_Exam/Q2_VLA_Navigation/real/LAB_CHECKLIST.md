# Q2 lab checklist: Room 101 (SmolVLA language-instructed navigation on the real Go2)

> **Connection (6 Dec 2026): the dog is reached over the lab router at `192.168.0.10` (WebRTC, `--link wifi`,
> the same connection as the dog repo's `scripts/real_mission.py --ip 192.168.0.10`), not the Ethernet/DDS link.**
> Check: `ping -c 2 192.168.0.10`. `--ip <addr>` if the dog's address changes. Python: `~/go2venv/bin/python`
> for recording and Q1; `~/venv_vla/bin/python` for the SmolVLA deploy (Q2). Over this link the LiDAR is the
> dog's voxel map and a take-over with the remote is not detected by the script: **press any key in the terminal
> to stop a run** (the remote still controls the dog). `--link go2` (Ethernet, 192.168.123.161) still works.

**Part A never makes the dog move by itself** (you drive with the Unitree remote; the laptop only records).
**Part B is the only part where the dog walks on its own** (SmolVLA drives, Phase 2's safety layer has the
last word). Claude never runs Part B.

Network, DDS and the sensor check: as in the dog repo's `Phase_2_Investigator/real_robot/LAB.md` ("Before every
session"). Keep the TurtleBot off.

## 0. Before you go

- [ ] `git pull` in `ENG6010` and `Unitree-Dog-Claude-Dog-`. The LeRobot venv (`pip install -r requirements_vla.txt`
  in `Final_Exam/`: `lerobot[smolvla,dataset]==0.7.0`) and the model files (`~/.cache/huggingface`, about 2 GB:
  `lerobot/smolvla_base` and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`) are on the laptop.
- [ ] The fine-tuned checkpoint is on the laptop (`results/train/<run>/checkpoints/last/pretrained_model/`).
- [ ] **A GPU is strongly recommended for Part B**: on a CPU one prediction takes several seconds (measured
  values: `results/train/timing_cpu.json` and the latency fields of `results/eval/*.json`), so the dog stops and "thinks" every second of motion.
  With a GPU add `--device cuda --no-stop-think`.
- [ ] Simulator rehearsal of the exact command:
  ```bash
  cd ENG6010/Final_Exam/Q2_VLA_Navigation
  python real/deploy.py --link sim --ckpt <ckpt> --instruction "go to the red box" --sim-split test_scene --sim-episode 0
  ```
- [ ] Objects (the sim was trained on these; tell Claude if yours differ so the sim objects can be changed and
  the data re-collected): boxes 0.35–0.45 m (red, blue, green, yellow), chairs (black, brown, blue), an orange
  traffic cone, trash cans (grey, black, green). At least **4 objects**, of which two share a colour or a type
  (e.g. red box + blue box + red chair), so the instruction must be read.

## 1. In the room (15 min)

- [ ] `python scripts/real_check.py --seconds 15` (dog repo) → **PASS** on odometry, LiDAR, camera.
- [ ] Tape a **start cross** S (with a heading arrow) and 2 alternative starts S2, S3.
- [ ] Place the objects ≥ 1.2 m apart, 2–5 m from S. Photograph the layout from above/corner and write the
  object list in the sheet. Use **layout L1** for Part A and **layout L2** (objects moved) for Part B.

## Part A: demonstrations (the dog does NOT move by itself) — about 45 min

For each demo: the dog on a start mark; you read the instruction aloud, start the recording, drive with the
remote to the named object, stop about 0.4 m in front of it, facing it, wait 1 s, press any key in the terminal,
then answer the y/n question (did it end within 0.75 m of the target, closest to it?).

```bash
cd ~/ENG6010/Final_Exam/Q2_VLA_Navigation
~/go2venv/bin/python real/record_demos.py --link wifi --session s1 --episode 0 --split real_train --instruction "go to the red box" \
    --target "red box" --objects "red box" "blue box" "red chair" "orange cone" 2>&1 | tee -a logs_s1.txt
~/go2venv/bin/python real/record_demos.py --link wifi --session s1 --episode 1 --split real_train --instruction "walk to the blue box" \
    --target "blue box" --objects "red box" "blue box" "red chair" "orange cone" 2>&1 | tee -a logs_s1.txt
# ... --episode counting up
```
- [ ] Aim for **30–50 demos**: every object as a target several times, from all three start marks, with the
  training phrasings ("go to the …", "walk to the …", "navigate to the …", "find the …", "move to the …",
  "head to the {object} that is {colour}"); some with the target behind the dog ("turn around and go to the …").
- [ ] Move 2 objects halfway through (a second layout L1b) so the data are not one fixed scene.
- [ ] Then 10 demos with `--split real_test` in layout L2 (held out; used only to compare with the expert).

## Part B: autonomous runs (THE DOG WALKS ON ITS OWN) — about 45 min

Layout L2. Rules: one person holds the remote the whole time; nobody within 1 m of the dog's path; stop at
the first sign of anything unexpected (any key in the terminal, or the remote).

```bash
~/venv_vla/bin/python real/deploy.py --link wifi --ckpt <ckpt> --instruction "go to the red box" --run L2_redbox_1 2>&1 | tee -a logs_s1.txt
~/venv_vla/bin/python real/deploy.py --link wifi --ckpt <ckpt> --instruction "please approach the blue box" --run L2_bluebox_1 2>&1 | tee -a logs_s1.txt
```
- [ ] 10 runs with training phrasings + 5 with held-out phrasings ("please approach the …", "make your way to
  the …", "stop next to the …"), targets spread over the objects.
- [ ] 3 runs with a **wrong-object check**: two same-type objects (red box, blue box), ask for each in turn.
- [ ] (if time) the sim-only and the sim+real checkpoints on the same 5 instructions.
- [ ] Film every run; after each, tape-measure the distance from the dog's nose to the target and to the
  nearest other object, and note any contact / take-over.

## Sheet (copy into `real/lab_sheet_s1.csv`)

```
date,run,checkpoint,layout,start,instruction,target,phrasing(train/test),result_printed,nose_to_target_m,nearest_other_object,nose_to_nearest_other_m,success(y/n),wrong_object(y/n),contact(y/n),takeover(y/n),video_file,notes
```

## Send back

- [ ] `training_data/raw_real/` (Part A), `results/deploy/` (Part B), `real/lab_sheet_s1.csv`, `logs_s1.txt`,
  the layout photos and the videos (or YouTube links for `media/YOUTUBE.md`).

Then Claude can (no dog needed): convert the demos (`scripts/to_lerobot.py --real real_train`), train the
sim+real model (GPU command in the README), and write the real-dog results from these files only.
