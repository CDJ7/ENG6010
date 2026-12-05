# Status (updated as work progresses)

Last update: 5 Dec 2026, 06:20 UTC. Everything below runs unattended (job scripts chain each step when its inputs exist). Compute: cloud container, 4 CPU cores, no GPU.

## Q1: DreamerV3
| Item | State |
|---|---|
| DreamerV3 code, 2-D twin, MuJoCo evaluation env, tests (20 pass) | done |
| Training data: sim_prefill (49 episodes, 5,073 steps), floor maps, data README | done |
| Main runs, 3 seeds × 60k steps | **running** (relaunched 05:45 after the actor fix; 5k-step pilots of the fix reached 30–57 % 2-D success; ~2.8 env steps/s each; ETA ~11:45) |
| Ablations (latent, symlog, horizon; 2 seeds × 25k; H=200 1 seed × 2k) | queued after the main runs (~11 h at 3 in parallel; ETA ~23:00) |
| MuJoCo held-out evaluation, open-loop tests, videos, plots | after training |
| README sections 7–9, 11; report docx | after evaluation |
| Real dog: record_teleop / convert / deploy scripts (sim-tested), LAB_CHECKLIST | done; **lab session needed** |

## Q2: SmolVLA
| Item | State |
|---|---|
| Object scenes, Phase 2 expert, recorder, splits (train / val / test_place / test_phrase / test_scene) | done |
| Sim demos: 300 train + 4 × 30 test/val | **collecting** (~1.5 min per episode while Q1 trains) |
| LeRobot v3 converter, SmolVLA train wrapper, closed-loop evaluator, deploy, record_demos, tests (12 pass) | done (smoke-tested end to end) |
| SmolVLA CPU fine-tune | queued: starts when the 300 train demos exist (~10:00); length chosen from the measured step time for a ~3.5 h run at batch 8 |
| Evaluation (expert, VLA, blank / shuffled instruction) | queued after the test demos: 20 episodes per condition on test_scene / test_place / test_phrase (+ train split as a memorisation check); sim+real needs the lab |
| README, report docx | after evaluation |
| Real dog: LAB_CHECKLIST, demos | **lab session needed**; a GPU is needed for responsive real-time control |

## Waiting on the user
1. Exam due date. 2. Which objects are in Room 101 (Q2 sim objects can be changed to match).
3. OK to upload large data / checkpoints to the Hugging Face Hub? 4. Canvas VLA-navigation slides (for references).
5. A lab session for each question (checklists in each `real/` folder). 6. Access to a GPU for the full SmolVLA run.
