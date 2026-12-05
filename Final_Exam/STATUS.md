# Status (updated as work progresses)

Last update: 5 Dec 2026, 17:00 UTC. Everything below runs unattended (job scripts chain each step when its inputs exist). Compute: cloud container, 4 CPU cores, no GPU.

## Q1: DreamerV3
| Item | State |
|---|---|
| DreamerV3 code, 2-D twin, MuJoCo evaluation env, tests (20 pass) | done |
| Training data: sim_prefill (49 episodes, 5,073 steps), floor maps, data README | done |
| Main runs, 3 seeds × 60k steps | done 13:20: 2-D success 93 / 93 / 90 % at 60k steps (7.6 h each) |
| Ablations (latent, symlog, horizon; 2 seeds × 25k; H=200 1 seed × 2k) | **running** since 13:17, 3 in parallel; 14 runs of ~3.2 h each → ETA ~06:00 on 6 Dec (later if Q2 evaluation competes for the CPU) |
| MuJoCo held-out evaluation (standard set) | done: DreamerV3 98 / 95 / 100 % success, planner 95 %, random 10 % (60 episodes each) |
| Harder held-out set (goals 4–10 m) | done: DreamerV3 93 / 90 / 78 % (s0/s1/s2), with safety layer 93 % and 0 collisions, planner 37 % (37 of its 38 failures: never moves), random 0 % (README 7.3) |
| Open-loop tests (with hold-last / mean-scan baselines), dream video, mission + progress videos | done (videos now replay evaluated episodes exactly) |
| README sections 7 and 9 | written; sections 8, 11 and the final report docx after the ablations (draft docx rendered) |
| Real dog: record_teleop / convert / deploy scripts (sim-tested), LAB_CHECKLIST | done; **lab session needed** |

## Q2: SmolVLA
| Item | State |
|---|---|
| Object scenes, Phase 2 expert, recorder, splits (train / val / test_place / test_phrase / test_scene) | done |
| Sim demos: 300 train + 4 × 30 test/val | done (`training_data/README.md` regenerated) |
| LeRobot dataset `go2_vla_nav_sim` | done: 286 episodes (expert successes without collision), 48,118 frames; files < 42 MB |
| LeRobot v3 converter, SmolVLA train wrapper, closed-loop evaluator, deploy, record_demos, tests (12 pass) | done (smoke-tested end to end) |
| SmolVLA CPU fine-tune `sim_only_cpu` | done: 500 steps at batch 8 in 2.7 h, final loss 0.394 (`results/train/sim_only_cpu/`). In 4 test_scene episodes it never reached the target (all 60 s time-outs, many safety-layer interventions): undertrained. |
| Continuation `sim_only_cpu2` (from the 500-step weights, fresh LR schedule) | **running**: step ~700 / 1,000 at 16:30 (~24 s/step), ETA ~18:30; then evaluation with a 40 s limit, 2 in parallel (70 episodes, several hours) |
| 500-step model, diagnostic | 0 / 4 on test_scene and 0 / 4 on the training split (ends 0.9–2.5 m from the target there) |
| Expert on test_scene | 18/30 success: all 12 failures are in `scenesmith_house_186`, 10 of them because Phase 2's Navigator reports *no path* (re-checked with its verbose log: `Q2_VLA_Navigation/results/eval/checks/`). VLA results will be reported on all 30 and on the 18 expert-feasible episodes. Test_scene episode 29 crashed the sampler (approach point off the map); fixed (resample), other episodes unchanged. |
| Evaluation (expert, VLA, blank / shuffled instruction) | queued after the test demos: 20 episodes per condition on test_scene / test_place / test_phrase (+ train split as a memorisation check); sim+real needs the lab |
| README | sections 7.1–7.3 written (data, expert, CPU cost, 500-step diagnostic); 7.4 and 8 after evaluation |
| Real dog: LAB_CHECKLIST, demos | **lab session needed**; a GPU is needed for responsive real-time control |

## Waiting on the user
1. Exam due date. 2. Which objects are in Room 101 (Q2 sim objects can be changed to match).
3. OK to upload large data / checkpoints to the Hugging Face Hub? 4. Canvas VLA-navigation slides (for references).
5. A lab session for each question (checklists in each `real/` folder). 6. Access to a GPU for the full SmolVLA run.

Note: an 80 MB LeRobot video was pushed once (commit e681ef2) before the 40 MB file cap; it is no longer tracked but stays in git history (rewriting main needs your OK).
