# Real-dog DreamerV3 runs (Wi-Fi link): what each run ran with

| Runs | Policy | Wi-Fi LiDAR map handling | Notes |
|---|---|---|---|
| `*_INVALID_stand_bug` | raw | - | dog never left the locked StandUp pose (stand commands sent back to back); not trials |
| G1_try1-3, G2_try1, G4_try3-5 | raw (leans right) | floor voxels 4-12 cm and overhangs 60-70 cm counted as obstacles by the SafetyLayer | stalls next to "obstacles" are partly this bug |
| G2_try2 | mirror-symmetric | same bug | blocked after 0.5 m by floor / overhang points (front clearance clear) |
| from 21:20, 6 Dec | mirror-symmetric (`summary.json` "policy") | map cut to 0.10-0.60 m above the floor (common/wifi_link.py) | the setup to report |

Found from the logs: `sent` vx = 0 for 45 s with `lidar_front` 1.5-2.6 m; a sensor-only check on the dog showed floor
voxels up to 8 cm high and a single 0.68 m point in the safety corridor; with the 0.10-0.60 m cut the SafetyLayer
passes vx 0.3 at the same spot (front clearance 2.90 m).

**Dog camera (23:05 on):** G1_try4 not counted: a person stood in front of the dog, the safety layer kept it still and the
operator stopped it (it never moved). G1_try5, G2_try8, G3_try5 counted; they have front.mp4.

**Goal positions (found 21:40, 6 Dec):** the taped goal was 3.0 m straight ahead of S for every goal. Until then the
helper sent G2 = (3.0, 1.0 left), G3 = (2.5, 1.5 right), G4 = (4.0, 0.5 left), the checklist defaults, so
G2_try1-3 and G4_try3-5 drove to a point that was not the tape mark (G1 runs were correct). From then on all
goals are (3.0, 0.0). The Part A meta.json goals were corrected the same way (old value kept as
goal_fwd_left_m_helper_default).
