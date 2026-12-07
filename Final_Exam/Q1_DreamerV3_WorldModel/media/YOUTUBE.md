# Q1 videos

Local files are in this folder (made by `scripts/make_videos.py` and `scripts/dream_video.py`; each `.json` next to a
video holds the episode result, which matches the evaluation CSV in `results/eval_mujoco/`). Upload them and
replace each `YOUTUBE_LINK_TODO` with the link (unlisted is fine). Every `.mp4` has a short `.gif` preview.

| # | Video | Local file | Result | YouTube |
|---|---|---|---|---|
| 1 | DreamerV3 (main_s0), held-out MuJoCo warehouse #8: chase camera + top-down map with LiDAR | `q1_mission_dreamer_csi_warehouse_ep8.mp4` | success, 22.4 s, 5.83 m | YOUTUBE_LINK_TODO |
| 2 | Phase 2 planner on the same warehouse episode | `q1_mission_planner_csi_warehouse_ep8.mp4` | time-out, never moves ("no path") | YOUTUBE_LINK_TODO |
| 3 | DreamerV3, held-out apartment #16 | `q1_mission_dreamer_csi_apartment_ep16.mp4` | success, 12.3 s | YOUTUBE_LINK_TODO |
| 4 | DreamerV3, held-out office #9 | `q1_mission_dreamer_csi_office_ep9.mp4` | success, 7.9 s | YOUTUBE_LINK_TODO |
| 5 | The one standard-set collision of main_s0 (apartment #12) | `q1_mission_dreamer_csi_apartment_ep12.mp4` | collision at step 53 | YOUTUBE_LINK_TODO |
| 6 | Same episode with the LiDAR safety layer (it does not trigger) | `q1_mission_dreamer_safety_csi_apartment_ep12.mp4` | collision at step 53, 0 interventions | YOUTUBE_LINK_TODO |
| 7 | Training progress: the same three 2-D episodes with the 5k, 30k and 60k actors | `q1_training_progress_main_s0.mp4` | `q1_training_progress_main_s0.json` | YOUTUBE_LINK_TODO |
| 8 | Dream vs reality: real LiDAR vs the world model's open-loop imagination | `q1_dream_vs_real_sim.mp4` | `q1_dream_vs_real_sim.json` | YOUTUBE_LINK_TODO |
| 9 | **Real Go2**, the lab room, goals G1–G4: phone videos of the counted runs (G1_try1–3, 5; G2_try5–8; G3_try1–5; G4_try6–8) | phone (`<run>.mp4`, see `real/lab_sheet_s1.csv`) | 14/16 within 0.35 m (tape) | YOUTUBE_LINK_TODO |
| 10 | **Real Go2** G1, no obstacles: log replay of the 3 counted runs (top-down, start frame) | `q1_real_G1.mp4` | 4/4 arrived (odometry), 3/4 by tape: 0, 0.37, 0.18, 0.05 m | YOUTUBE_LINK_TODO |
| 11 | **Real Go2** G2, box on the line: log replay | `q1_real_G2.mp4` | 4/4; tape 0.25, 0.07, 0.30, 0.05 m | YOUTUBE_LINK_TODO |
| 12 | **Real Go2** G3, ~1 m gap: log replay (try1 stuck at the gap) | `q1_real_G3.mp4` | 4/5; tape 1.0, 0.20, 0.07, 0.17, 0.00 m | YOUTUBE_LINK_TODO |
| 13 | **Real Go2** G4, chair + bin: log replay | `q1_real_G4.mp4` | 3/3; tape 0.20, 0.34, 0.08 m | YOUTUBE_LINK_TODO |
| 14 | **Real Go2, the dog's own front camera** G1, no obstacles | `q1_real_dogcam_G1_try5.mp4` | arrived, tape 0.05 m | YOUTUBE_LINK_TODO |
| 15 | **Real Go2, the dog's own front camera** G2, box on the line | `q1_real_dogcam_G2_try8.mp4` | arrived, tape 0.05 m | YOUTUBE_LINK_TODO |
| 16 | **Real Go2, the dog's own front camera** G3, ~1 m gap | `q1_real_dogcam_G3_try5.mp4` | arrived, tape 0.00 m | YOUTUBE_LINK_TODO |
