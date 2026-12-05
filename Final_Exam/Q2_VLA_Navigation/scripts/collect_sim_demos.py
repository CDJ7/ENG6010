"""Collect expert demonstrations for Q2 in the MuJoCo Go2 (raw format; scripts/to_lerobot.py converts them).

    python scripts/collect_sim_demos.py --split train --episodes 300
    python scripts/collect_sim_demos.py --split test_scene --episodes 30

Splits (seeds never overlap; each split's specs are deterministic in (scene, seed)):
    train        scenes csi_simple_room / csi_apartment / scenesmith_house_185, seeds 0..        training phrasings
    val          same scenes, seeds 50000..  (held-out object placements)                    training phrasings
    test_place   same scenes, seeds 100000.. (held-out placements)                            training phrasings
    test_scene   held-out scenes csi_office / scenesmith_house_186, seeds 200000..           training phrasings
    test_phrase  training scenes, seeds 150000.. (held-out placements)                        held-out phrasings
Per episode: training_data/raw_sim/<split>/ep_XXXX/
    frames.mp4   front camera, 320 x 240, 10 Hz (H.264)
    data.npz     state (T, 6) [vx, vy, wz measured, previous command], action (T, 3) [vx, vy, wz command, m/s, rad/s],
                 pose (T, 3), t (T,)
    meta.json    instruction, objects, target, start, expert outcome
Resumable: finished episodes (meta.json present) are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
from envs.vla_scene import VlaScene, run_expert, sample_episode  # noqa: E402

import numpy as np  # noqa: E402

from common.video import write_mp4  # noqa: E402
from envs.objects import SCENES_TEST, SCENES_TRAIN  # noqa: E402

RAW = Q2 / "training_data" / "raw_sim"
SPLITS = {"train": (SCENES_TRAIN, 0, "train"), "val": (SCENES_TRAIN, 50000, "train"),
          "test_place": (SCENES_TRAIN, 100000, "train"), "test_phrase": (SCENES_TRAIN, 150000, "test"),
          "test_scene": (SCENES_TEST, 200000, "train")}


def spec_for(split, i):
    scenes, base, phr = SPLITS[split]
    return sample_episode(scenes[i % len(scenes)], base + i, split, phr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(SPLITS), default="train")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0, help="unused: episodes are seeded by (split, index)")
    a = ap.parse_args()
    out = RAW / a.split
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i in range(a.first, a.first + a.episodes):
        d = out / f"ep_{i:04d}"
        if (d / "meta.json").exists():
            continue
        spec = spec_for(a.split, i)
        scene = VlaScene(spec)
        try:
            t1 = time.time()
            rec, res = run_expert(scene, a.max_steps)
        finally:
            scene.close()
        d.mkdir(parents=True, exist_ok=True)
        write_mp4(rec.frames, d / "frames.mp4", fps=10)
        np.savez_compressed(d / "data.npz", state=np.asarray(rec.state, np.float32),
                            action=np.asarray(rec.action, np.float32), pose=np.asarray(rec.pose, np.float32),
                            t=np.asarray(rec.t, np.float32))
        meta = {**spec.to_dict(), "index": i, "expert": res, "frames": len(rec), "fps": 10,
                "image_size": [int(rec.frames[0].shape[1]), int(rec.frames[0].shape[0])],
                "wall_s": round(time.time() - t1, 1)}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"[{a.split}] {i}: '{spec.instruction}' -> success={res['success']} wrong={res['wrong_object']} "
              f"steps={len(rec)} ({time.time() - t1:.0f} s, total {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
