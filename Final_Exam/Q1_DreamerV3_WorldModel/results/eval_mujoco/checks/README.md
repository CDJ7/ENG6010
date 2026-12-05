# Pipeline checks (not results)

Small runs of the 5k-step pilot `results/runs/pilot2_a3e5_s1` used to test the evaluation code before the main
runs finished. Not quoted as results.

* `check_pilot2_s1`: 9 episodes, before per-episode seeding. Re-running the same episode gave different outcomes
  (collision at step 51 in 2 of 3 runs, success in 1): the agent samples its posterior latent z while acting
  (as DreamerV3 does) from an unseeded random stream. The simulator itself is deterministic (identical
  observations for identical commands). Fix: `scripts/evaluate.py: episode_seed` seeds torch per episode.
* `check_det_a`: 6 episodes with per-episode seeds; `make_videos.py mission` replays an evaluated episode with the
  same seed (csi_apartment episode 1: 87 steps and success in both; path 2.323 m vs 2.309 m, the camera rendering in
  the video run nudges MuJoCo's contact-solver warm start).
