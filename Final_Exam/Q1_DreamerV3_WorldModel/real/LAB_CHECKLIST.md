# Q1 lab checklist: Room 101 (DreamerV3 goal-reaching on the real Go2)

> **Connection (6 Dec 2026): the dog is reached over the lab router at `192.168.0.10` (WebRTC, `--link wifi`,
> the same connection as the dog repo's `scripts/real_mission.py --ip 192.168.0.10`), not the Ethernet/DDS link.**
> Check: `ping -c 2 192.168.0.10`. `--ip <addr>` if the dog's address changes. Python: `~/go2venv/bin/python`
> for recording and Q1; `~/venv_vla/bin/python` for the SmolVLA deploy (Q2). Over this link the LiDAR is the
> dog's voxel map and a take-over with the remote is not detected by the script: **press any key in the terminal
> to stop a run** (the remote still controls the dog). `--link go2` (Ethernet, 192.168.123.161) still works.

Two parts. **Part A never makes the dog move by itself** (you drive with the Unitree remote; the laptop only
records). **Part B is the only part where the dog walks on its own** (the DreamerV3 actor drives it, Phase 2's
safety layer has the last word). Claude never runs Part B: you do, with the remote in your hand.

Network, DDS and the sensor check are exactly as in the dog repo's
[`Phase_2_Investigator/real_robot/LAB.md`](https://github.com/CDJ7/Unitree-Dog-Claude-Dog-/blob/main/Phase_2_Investigator/real_robot/LAB.md)
("Before every session"). Keep the TurtleBot off (both use DDS domain 0).

## 0. Before you go (at home, 10 min)

- [ ] `git pull` in both `ENG6010` and `Unitree-Dog-Claude-Dog-` on the lab laptop.
- [ ] The trained actor is in `Final_Exam/Q1_DreamerV3_WorldModel/results/runs/main_s0/final.pt` (committed).
- [ ] Simulator rehearsal of the exact deploy command (safe anywhere, the real dog's code path over SimLink):
  ```bash
  cd ENG6010/Final_Exam/Q1_DreamerV3_WorldModel
  python real/deploy.py --link sim --ckpt results/runs/main_s0/final.pt --sim-episode 3 --run rehearsal
  ```
  It must print a `summary.json` with `"result": "arrived"` or a clear reason.
- [ ] Bring: dog, full battery, charged remote, laptop, Ethernet cable, tape measure (5 m), painter's tape,
  marker, 3–4 obstacles about knee height (boxes, bins, chairs), a phone for video.

## 1. In the room (15 min)

- [ ] Router and network up, `python scripts/real_check.py --seconds 15` (dog repo, Phase_2_Investigator)
  says **PASS** for odometry, LiDAR and camera. Write down the floor-height line; if it is not 0.31 ± 0.06 m,
  add `--body-height <value>` to every command below.
- [ ] Tape a **start cross** on the floor (S) and mark the dog's facing direction with an arrow.
- [ ] Tape **four goals** measured from S (metres forward, metres left of the dog's start heading):

  | Goal | forward | left | Obstacles between S and the goal |
  |---|---|---|---|
  | G1 | 3.0 | 0.0 | none (straight line) |
  | G2 | 3.0 | 1.0 | one box on the straight line at 1.5 m forward |
  | G3 | 2.5 | -1.5 | two boxes forming a gap ~1.0 m wide |
  | G4 | 4.0 | 0.5 | a chair + a bin, path must go round them |

  Adjust to the room; **write the real numbers in the sheet** (they go on the command line).

## Part A: teleop recordings (the dog does NOT move by itself) — about 30 min

These are the `real_teleop` training data (real observations for the world-model open-loop test and the
data README). For each goal, 2–3 episodes, driven smoothly with the remote at walking pace, from S to the goal.

```bash
cd ~/ENG6010/Final_Exam/Q1_DreamerV3_WorldModel
~/go2venv/bin/python real/record_teleop.py --link wifi --session s1 --episode 0 --goal 3.0 0.0 --notes "G1, no obstacles" 2>&1 | tee -a logs_s1.txt
~/go2venv/bin/python real/record_teleop.py --link wifi --session s1 --episode 1 --goal 3.0 1.0 --notes "G2, box at 1.5 m" 2>&1 | tee -a logs_s1.txt
# ... one line per episode, --episode counting up
```

- [ ] Put the dog on S, facing the arrow, **before** each command. Press any key in the terminal to stop
  the recording when the dog stands on the goal mark.
- [ ] If the dog touched anything, write the time (seconds, from the terminal print) in the sheet and add
  `"collision_t": <seconds>` to that episode's `meta.json` afterwards.
- [ ] Also record 2 episodes that wander (no goal: omit `--goal`) for 30–60 s around the obstacles.
- [ ] After the session (no dog needed): `python real/convert_to_replay.py` → `training_data/real_teleop/`.

## Part B: autonomous runs (THE DOG WALKS ON ITS OWN) — about 30 min

Rules: one person holds the remote the whole time (taking over with the remote stops the run); nobody
stands within 1 m of the dog's path; the area beyond each goal is clear for 2 m; stop at the first sign of
anything unexpected (any key in the terminal stops it too).

Per goal, 3 tries (`--run` names the log folder; the goal numbers are the measured ones):
```bash
~/go2venv/bin/python real/deploy.py --link wifi --ckpt results/runs/main_s0/final.pt --goal 3.0 0.0 --run G1_try1 2>&1 | tee -a logs_s1.txt
~/go2venv/bin/python real/deploy.py --link wifi --ckpt results/runs/main_s0/final.pt --goal 3.0 1.0 --run G2_try1 2>&1 | tee -a logs_s1.txt
~/go2venv/bin/python real/deploy.py --link wifi --ckpt results/runs/main_s0/final.pt --goal 2.5 -1.5 --run G3_try1 2>&1 | tee -a logs_s1.txt
~/go2venv/bin/python real/deploy.py --link wifi --ckpt results/runs/main_s0/final.pt --goal 4.0 0.5 --run G4_try1 2>&1 | tee -a logs_s1.txt
```
- [ ] Film every run with the phone (whole room in view). Name the clip like the `--run`.
- [ ] After each run, **measure the distance from the dog's centre to the goal mark** with the tape and
  write it in the sheet (odometry drifts, so the tape is the ground truth; success = within 0.35 m, the same radius as in
  simulation).
- [ ] Note any contact (even a light touch), any remote take-over and why.

## Sheet (copy into `real/lab_sheet_s1.csv`)

```
date,run,goal,fwd_m,left_m,obstacles,result_printed,tape_dist_to_goal_m,contact(y/n),takeover(y/n),video_file,notes
```

## Send back (commit to the repo or upload)

- [ ] `training_data/real_teleop/raw/` (Part A) and `results/deploy/` (Part B: `log.jsonl`, `summary.json`, `front.mp4` = the dog's camera)
- [ ] `real/lab_sheet_s1.csv` and `logs_s1.txt`
- [ ] the phone videos (or YouTube links for `media/YOUTUBE.md`)

Then Claude can (no dog needed) convert the teleop logs, run the real-data open-loop test
(`scripts/openloop.py`), and write the real-dog section of the README and report from these files only.
