# Pipeline checks (not results)

Small runs of the 5k-step pilot `results/runs/pilot2_a3e5_s1` used to test the evaluation code before the main
runs finished. Not quoted as results.

* `check_pilot2_s1`: 9 episodes, before per-episode seeding. Re-running the same episode gave different outcomes
  (collision at step 51 in 2 of 3 runs, success in 1): the agent samples its posterior latent z while acting
  (as DreamerV3 does) from an unseeded random stream. The simulator itself is deterministic (identical
  observations for identical commands). Fix: `scripts/evaluate.py: episode_seed` seeds torch per episode.
* `check_det_a`: 6 episodes with per-episode seeds; `make_videos.py mission` replays an evaluated episode with the
  same seed (csi_apartment episode 1: 87 steps and success in both; path 2.323 m vs 2.309 m). This small
  difference was first put down to rendering; the real cause was found later: `make_videos.py` seeded torch
  *before* building the actor, whose initialisation draws random numbers, so the video's posterior samples
  differed from the evaluation's. Rendering only reads the MuJoCo state. Fixed (seed after loading, as in
  `evaluate.py`); after the fix the video of the main_s0 collision episode (csi_apartment #12) matches the
  evaluation exactly (collision at step 53, path 1.558 m, final distance 0.845 m).
