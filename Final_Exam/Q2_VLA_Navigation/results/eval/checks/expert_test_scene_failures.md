# Why the expert fails 12 of 30 test_scene episodes

Re-run of the expert (`envs/vla_scene.py: run_expert(..., verbose=True)`) on the failed test_scene specs,
5 Dec 2026, counting the Navigator's "no path to ..." log lines (3 planning attempts per episode).

| episode | final distance to target edge (m) | "no path" lines |
|---|---|---|
| 1 | 3.082 | 3 |
| 3 | 4.714 | 3 |
| 5 | 3.813 (recorded 3.812) | 3 |
| 7 | 3.907 | 0 |
| 13 | 4.894 | 3 |
| 15 | 0.248 (bearing 54°, not facing) | 2 |
| 17 | 2.96 | 3 |
| 19 | 4.531 | 3 |
| 21 | 4.85 | 3 |
| 23 | 3.039 | 3 |
| 25 | 3.128 | 3 |
| 27 | 3.3 | 3 |

All are in `scenesmith_house_186`. Final distances match `results/eval/expert_test_scene.json`.
