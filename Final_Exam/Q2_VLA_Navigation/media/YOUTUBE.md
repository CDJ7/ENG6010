# Q2 videos

**YouTube (Q2, all valid real-Go2 runs in one video):** https://youtu.be/aSE-5tgRA6g

Made by `scripts/make_videos.py` from `training_data/raw_sim/` (expert) and `results/videos/<tag>/` (written by
`scripts/evaluate.py --video N`): front camera with the instruction, next to a top-down map with the target ringed
and the path walked. Upload and replace each `YOUTUBE_LINK_TODO` (unlisted is fine). Each `.mp4` has a `.gif` preview.

| # | Video | Local file | Result | YouTube |
|---|---|---|---|---|
| 1 | Expert demonstrations, 4 instructions (train split #0, 7, 21, 40) | `expert_demos.mp4` | 4 successes | YOUTUBE_LINK_TODO |
| 2 | SmolVLA 1.5k steps, held-out buildings (test_scene #0–2) | `vla_test_scene.mp4` | 3 failures (time limit) | YOUTUBE_LINK_TODO |
| 3 | Same model, blank instruction (test_scene #0) | `vla_test_scene_blank.mp4` | failure | YOUTUBE_LINK_TODO |
| 4 | Re-run of the test_place #3 success ("turn around and stop at the black chair") | `vla_test_place_ep3_rerun.mp4` | failure: ends next to the chair, facing another object | YOUTUBE_LINK_TODO |
| 5 | **Real Go2**, lab room: every valid instructed run (VLA alone, then detector-guided) | `../../media_youtube/Q2_real_go2_runs.mp4` | 4/6 by tape (detector-guided) | https://youtu.be/aSE-5tgRA6g |
