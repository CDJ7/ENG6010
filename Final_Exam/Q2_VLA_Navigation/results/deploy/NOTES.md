# Q2 deploy runs: notes

**Action-frame bug (found 7 Dec 2026, 00:30).** The real demos were recorded with the dog's body-frame velocity
rotated a second time by its odometry heading (`real/record_demos.py`, fixed), so the real actions pointed in a
different direction in every demo. The first sim+real model (`sim_real_gpu`) learned from them and, on the dog,
commanded full sideways-left and reverse on almost every step (`L2_sim_real_00_INVALID_action_frame`: into a wall,
time limit). That run and the sim rehearsal of that model are kept but do not count. The demos were corrected
exactly (`real/fix_wifi_action_frame.py`: within 0-2 deg of the odometry velocity in all 46), the dataset rebuilt
(`go2_vla_nav_simreal_v2`) and the model retrained (`sim_real_v2_gpu`). The sim-only model never saw real data and
is unaffected.

**Ghost points (7 Dec, 02:00).** In L2_sim_real_v2_01 and _02 the model commanded forward (~0.17 m/s) but the safety
layer blocked it on 98-100 % of steps: the dog's LiDAR map held a few points 0.3-0.6 m ahead at 0.53-0.58 m height
while the camera showed an empty aisle (most likely a person leaning over the dog to place it, kept by the map).
Q2 deploy now ignores points above 0.50 m (`--ceiling`, the Go2 is ~0.40 m tall); checked on the dog: forward
allowed, nearest real obstacle 1.42 m. Both runs are kept as *_INVALID_ghost_points and were redone. The deploy log
now records the safety layer's front gap and nearest point every step.

**Gait dead zone (7 Dec, 02:20).** In the redone run 01 (`L2_sim_real_v2_01b_INVALID_deadzone`) the safety layer never
intervened, yet the dog walked 1.3 m in 60 s: the model mostly asked for 0.11-0.16 m/s forward, and the Go2 barely
walks below ~0.16 m/s (from all logged steps: 0.10-0.16 m/s sent -> 0.01-0.02 m/s walked; 0.26-0.31 -> 0.23; turning
tracks well). Deploy now maps forward commands above 0.04 m/s linearly from [0.04, 0.30] to [0.20, 0.30] on the real
dog (`--vx-floor`, before the safety layer; the model's own command is still what it gets back as state). Also, the
backpack was at 90 deg right, outside the camera's view. Runs from 01 on use the compensation.

**Compensation not sent (7 Dec, 02:30).** In `L2_sim_real_v2_02b_INVALID_comp_not_sent` the compensated forward speed
was computed and logged but the safety layer was still given the model's raw command, so the raw (dead-zone) speed
was sent and the dog crept (1.0 m in 60 s; the safety layer saw nothing ahead: front clear, nearest ~1.0 m; its
"interventions" in that log are this bug, sent != compensated). Fixed (`safety.filter(..., *comp)`), checked in the
simulator: sent = compensated (0.273 m/s for a model 0.230) whenever the safety layer is idle.

## L2_sim_real_v2_01 (7 Dec, valid, VLA alone): "walk to the black backpack", failed
After the speed-floor and safety fixes. The backpack was to the dog's right at the start; the VLA walked mostly
straight ahead, later turned right, 6.7 m path, time limit (60 s), never near the backpack (operator: "nowhere
close"). Mean command [0.139, 0.009, -0.084]; the safety layer changed 48% of commands. Not measured by tape (the
helper was quit), so it is not in lab_sheet_s1.csv.

## The dog's built-in obstacle avoidance was ON in every run above
Our WebRTC link never switched it off (the dog repo's main_wifi.py does, because it stops far from objects in a small
room). Read on the dog 7 Dec: enabled. From 7 Dec night, real/deploy.py switches it off for each run (Phase 2's
safety layer is the obstacle stop: 0.40 m nose gap, slowing from 0.90 m) and restores it at the end
(common/wifi_link.py avoidance_off; tested on the dog: read True -> set off -> read False -> set on -> read True).

## Detector-guided VLA (from 7 Dec night): real/deploy.py --detector guide, tag sim_real_v2_det
YOLO-World (yolov8s-worldv2, from the dog repo's Phase 2 POI detector) finds the instructed object by name; while it
is seen (or for 3 s after) its bearing steers the dog and LiDAR + box geometry decide "arrived" / "blocked"; otherwise
the VLA drives, and after 4 s unseen the dog turns in place (one full turn at most, then "target not found").
Detector measured on the 46 real L2 demos (last 40% of each, conf 0.2): blue bin 87%, black backpack 50-66%,
red box 0% as "red box" -> 30% as "red storage box" (alias used), red vacuum 0-2% under every name tried (the VLA
drives alone for it). Simulator check with a ground-truth stand-in for the detector (YOLO-World does not fire on the
simulator's flat-coloured primitives), 8 episodes: the run's verdict ("arrived" vs "blocked") agreed with the
simulator's success in 8/8. Live dry run on the dog (view-only link, no motion possible; dryrun_live_01): blue bin
found ~6 m away at 40 deg left, detector 9-11 ms/frame, VLA chunk 177 ms.
Simulator-only test folders: results/deploy/fakedet_*, detector_test_sim, vlaonly_sim_check.

## L2_sim_real_v2_det_02_DISCARDED (7 Dec): "navigate to the red vacuum", thrown out by the operator
Detector never saw the vacuum (0 detector steps, 405 search steps), ended "target not found" after a full turn,
6 m from it. Discarded at the operator's request and removed from lab_sheet_s1.csv; the vacuum is relabelled
"black vacuum" (it is mostly black, only the lid is red) for the runs that follow.

## sim_real_v3 (7 Dec, 03:46): vacuum relabelled "black vacuum", quick fine-tune
All real demos relabelled "red vacuum" -> "black vacuum" (meta.json keeps the old text under "relabel"). Dataset
go2_vla_nav_real_v3 = real_train only; 1000 steps, batch 32, from sim_real_v2 (loss 0.84 -> 0.72, 17 min).
Offline on the 11 held-out real demos (results/eval/offline_actions_real_test_sim_real_v3.json): v3 vs v2
turn-direction agreement 0.716 vs 0.691, walk direction 0.914 vs 0.904, mae_vx 0.067 vs 0.060: about the same.
Part B continues with tag sim_real_v3_det (detector-guided); runs sim_real_v2_det_00/01 used the v2 model.

## 8 Dec: vacuum removed from the real runs; condensed Part B (real/part_b.py --quick)
The detector cannot find the vacuum under any name, and the v3 run L2_sim_real_v3_det_02 ("navigate to the black
vacuum") ended "target not found"; the operator removed the vacuum from the real-dog evaluation (it stays in the
simulator and the training data; no retraining). That run is kept as L2_sim_real_v3_det_02_EXCLUDED_vacuum, not in
the sheet. Condensed plan for the remaining time: per object (red box, black backpack, blue bin) one training
phrasing (runs 00/01/03) and one held-out phrasing (runs 10/12/13).
Also from 8 Dec (after runs v3_det_00-03): runs 01/03 stopped ~0.7 m from the target for ~30 s sending 0.10-0.14 m/s
(safety slow-down below the Go2's gait dead zone) and run 00 sent 0.20 m/s without walking; so --arrive-m 0.45 -> 0.70 (0.80 tried first: a sim run "arrived" at 0.78 m, over the 0.75 m success line)
(nose to the target's LiDAR return), detector-mode minimum forward speed 0.26 m/s, and the stall check also fires when
the measured speed stays < 0.03 m/s for 3 s while forward is commanded.

## Final condensed Part B, model sim_real_v3 + detector (8 Dec): 4/6 successes by tape
| run | instruction | phrasing | printed result | tape (nose) | success |
|---|---|---|---|---|---|
| v3_det_00 | go to the red box | train | time limit | 1.5 m | n |
| v3_det_01 | walk to the black backpack | train | time limit | 0.75 m | y |
| v3_det_03 | go to the blue bin and stop | train | time limit | 0.70 m | y |
| v3_det_10 | please approach the black backpack | held-out | arrived (nose 0.69 m) | 0.70 m | y |
| v3_det_12 | stop next to the blue bin | held-out | arrived (safety stop 0.66 m, target centred) | 0.70 m | y |
| v3_det_13 | please approach the red box | held-out | arrived (nose 0.12 m) after 0.6 s | - | n |
Runs 00-03 used --arrive-m 0.45 and the old stall rule (they timed out at the target); 10-13 the 8 Dec settings.
Run 13 is a FALSE "arrived": 0.6 s after the start the LiDAR return along the red box's bearing was 0.12 m from the
nose (something next to the dog, not the red box 2+ m away). The image cross-check cannot veto it for the red box:
the red box sits on a cabinet above the camera's horizon, so there is no ground-contact range. Fix (not done, no lab
time left): ignore arrivals in the first ~2 s, or require the box to be large/cut off at the top for the red box.
Red box overall 0/2, black backpack 2/2, blue bin 2/2; held-out phrasings 2/3, training phrasings 2/3.
Video of all six: results/deploy/partb_sim_real_v3_det.mp4 (scripts/make_partb_video.py).
