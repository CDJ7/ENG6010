# Status (updated as work progresses)

Last update: 6 Dec 2026, 00:15 UTC. Everything below runs unattended (job scripts chain each step when its inputs exist). Compute: cloud container, 4 CPU cores, no GPU.

## Q1: DreamerV3
| Item | State |
|---|---|
| DreamerV3 code, 2-D twin, MuJoCo evaluation env, tests (20 pass) | done |
| Training data: sim_prefill (49 episodes, 5,073 steps), floor maps, data README | done |
| Main runs, 3 seeds × 60k steps | done 13:20: 2-D success 93 / 93 / 90 % at 60k steps (7.6 h each) |
| Ablations (latent, symlog, horizon; 2 seeds × 25k; H=200 1 seed × 2k) | **running**: 12 of 19 runs done, 4 running, 2 queued; the last (h50 seed 1, ~7 h) starts ~01:30 → ETA ~09:00 on 6 Dec. Then plots, README sections 8 and 11, final report. |
| MuJoCo held-out evaluation (standard set) | done: DreamerV3 98 / 95 / 100 % success, planner 95 %, random 10 % (60 episodes each) |
| Harder held-out set (goals 4–10 m) | done: DreamerV3 93 / 90 / 78 % (s0/s1/s2), with safety layer 93 % and 0 collisions, planner 37 % (37 of its 38 failures: never moves), random 0 % (README 7.3) |
| Open-loop tests (with hold-last / mean-scan baselines), dream video, mission + progress videos | done (videos now replay evaluated episodes exactly) |
| README sections 7 and 9 | written; sections 8, 11 and the final report docx after the ablations (draft docx rendered) |
| Real dog: record_teleop / convert / deploy scripts (sim-tested), LAB_CHECKLIST | done; **lab session needed** |

## Q2: SmolVLA
| Item | State |
|---|---|
| Scenes, expert, splits, 300 train + 4 × 30 test/val demos, LeRobot dataset (286 episodes, 48,118 frames) | done |
| Fine-tune on CPU: 500 steps (2.7 h) + 1,000 more from those weights (6.4 h), loss 0.39 → 0.32 | done |
| Closed-loop evaluation of the 1.5k-step model (70 episodes, 40 s limit) | done: **2 / 70 successes** (0 / 20 on held-out buildings), 0 collisions, every episode hits the time limit; blank / shuffled controls inconclusive at ~0 % |
| Offline action test | done: the model is close to the expert's command but no better than repeating the previous command (copycat shortcut); only its turn direction is better (94 % vs 88 %) |
| README sections 7–8, report `report/Q2_report.docx` (rendered), videos | done |
| Real dog | **lab session needed**, and first a GPU fine-tune (with the current model a real run would only repeat the sim failure) |

## Waiting on the user
1. Exam due date. 2. Which objects are in Room 101 (Q2 sim objects can be changed to match).
3. OK to upload large data / checkpoints to the Hugging Face Hub? 4. Canvas VLA-navigation slides (for references).
5. A lab session for each question (checklists in each `real/` folder). 6. Access to a GPU for the full SmolVLA run.

Note: an 80 MB LeRobot video was pushed once (commit e681ef2) before the 40 MB file cap; it is no longer tracked but stays in git history (rewriting main needs your OK).
