# Status (updated as work progresses)

Last update: 5 Dec 2026, 04:55 UTC. Compute: cloud container, 4 CPU cores, no GPU.

## Q1: DreamerV3
| Item | State |
|---|---|
| DreamerV3 code, 2-D twin, MuJoCo evaluation env, tests (20 pass) | done |
| Training data: sim_prefill (49 episodes, 5,073 steps), floor maps, data README | done |
| Main runs, 3 seeds × 60k steps | **restarting**: the first runs (04:13–05:15) hit an actor bug (clipped actions in the REINFORCE log-prob → saturated actor); fixed, archived in `results/invalid_actor_clip_bug/`; 5k-step pilots of the fix running (05:20) |
| Ablations (latent, symlog, horizon; 2 seeds × 25k; H=200 1 seed × 2k) | queued after the main runs (~11 h at 3 in parallel) |
| MuJoCo held-out evaluation, open-loop tests, videos, plots | after training |
| README sections 7–9, 11; report docx | after evaluation |
| Real dog: record_teleop / convert / deploy scripts (sim-tested), LAB_CHECKLIST | done; **lab session needed** |

## Q2: SmolVLA
| Item | State |
|---|---|
| Object scenes, Phase 2 expert, recorder, splits (train / val / test_place / test_phrase / test_scene) | done |
| Sim demos: 300 train + 4 × 30 test/val | **collecting** (~1.5 min per episode while Q1 trains) |
| LeRobot v3 converter, SmolVLA train wrapper, closed-loop evaluator, deploy, record_demos, tests (12 pass) | done (smoke-tested end to end) |
| SmolVLA CPU fine-tune | after Q1 frees the CPUs (timing measured then: `results/train/timing_cpu.json`) |
| Evaluation (expert, VLA, blank / shuffled instruction, sim-only vs sim+real) | after training |
| README, report docx | after evaluation |
| Real dog: LAB_CHECKLIST, demos | **lab session needed**; a GPU is needed for responsive real-time control |

## Waiting on the user
1. Exam due date. 2. Which objects are in Room 101 (Q2 sim objects can be changed to match).
3. OK to upload large data / checkpoints to the Hugging Face Hub? 4. Canvas VLA-navigation slides (for references).
5. A lab session for each question (checklists in each `real/` folder). 6. Access to a GPU for the full SmolVLA run.
