"""Convert raw Q2 episodes (sim demos and real teleop demos) into LeRobotDataset v3 format (LeRobot 0.7.0).

    python scripts/to_lerobot.py --name go2_vla_nav_sim --splits train            # training set
    python scripts/to_lerobot.py --name go2_vla_nav_sim_val --splits val
    python scripts/to_lerobot.py --name go2_vla_nav_simreal --splits train --real real_train   # sim + real mix

Run with the LeRobot venv (requirements: lerobot[smolvla]==0.7.0). Only expert episodes that succeeded without a
collision are kept for training (failed demos would teach failure); all are kept for evaluation splits with
--keep-failed. Features:
    observation.images.front   (240, 320, 3) video, the Go2 front camera, 10 Hz
    observation.state          (6,) float32  [vx, vy, wz] measured body velocity + previous command (m/s, rad/s)
    action                     (3,) float32  [vx, vy, wz] command (m/s, m/s, rad/s)
    task                       the instruction (string)
Writes training_data/lerobot/<name>/ and training_data/lerobot/<name>.summary.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
sys.path.insert(0, str(Q2 / "scripts"))
DATA = Q2 / "training_data"

FEATURES = {
    "observation.images.front": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (6,),
                          "names": ["vx", "vy", "wz", "prev_cmd_vx", "prev_cmd_vy", "prev_cmd_wz"]},
    "action": {"dtype": "float32", "shape": (3,), "names": ["vx", "vy", "wz"]},
}


def raw_episodes(folder, keep_failed=False):
    for d in sorted(Path(folder).glob("ep_*")):
        m = d / "meta.json"
        if not m.exists():
            continue
        meta = json.loads(m.read_text())
        ok = meta.get("expert", {}).get("success", True) and not meta.get("expert", {}).get("collision", False)
        if ok or keep_failed:
            yield d, meta


def load_frames(path, size=(320, 240)):
    import cv2
    import imageio.v2 as imageio
    out = []
    for f in imageio.get_reader(str(path)):
        if f.shape[1::-1] != size:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", nargs="*", default=["train"], help="raw_sim/<split> folders")
    ap.add_argument("--real", nargs="*", default=[], help="raw_real/<split> folders")
    ap.add_argument("--keep-failed", action="store_true")
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--blank-task", action="store_true", help="replace instructions by '' (ablation data)")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    a = ap.parse_args()
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = DATA / "lerobot" / a.name
    if root.exists():
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id=f"local/{a.name}", fps=10, features=FEATURES, root=root, robot_type="unitree_go2",
                               use_videos=True, video_files_size_in_mb=40, data_files_size_in_mb=40)   # keep every file < 50 MB for GitHub
    from rescore_demos import rescore                      # expert outcome with the current success definition
    for s in a.splits:
        for d in sorted((DATA / "raw_sim" / s).glob("ep_*")):
            if (d / "meta.json").exists():
                rescore(d)
    sources = [(DATA / "raw_sim" / s, "sim") for s in a.splits] + [(DATA / "raw_real" / s, "real") for s in a.real]
    rows = []
    for folder, kind in sources:
        for d, meta in raw_episodes(folder, a.keep_failed):
            if a.max_episodes and len(rows) >= a.max_episodes:
                break
            z = np.load(d / "data.npz")
            frames = load_frames(d / "frames.mp4")
            T = min(len(frames), len(z["action"]))
            task = "" if a.blank_task else meta["instruction"]
            for t in range(T):
                ds.add_frame({"observation.images.front": frames[t], "observation.state": z["state"][t].astype(np.float32),
                              "action": z["action"][t].astype(np.float32), "task": task})
            ds.save_episode()
            rows.append({"episode_index": len(rows), "source": kind, "raw": str(d.relative_to(DATA)), "frames": T,
                         "instruction": meta["instruction"], "scene": meta.get("scene"), "split": meta.get("split"),
                         "target": meta["objects"][meta["target"]]["color"] + " " + meta["objects"][meta["target"]]["kind"]
                         if "objects" in meta else meta.get("target_name")})
    ds.finalize()
    summary = {"name": a.name, "root": str(root.relative_to(Q2)), "episodes": len(rows),
               "frames": sum(r["frames"] for r in rows), "sources": [str(s[0].relative_to(DATA)) for s in sources],
               "lerobot_version": __import__("lerobot").__version__, "fps": 10, "features": FEATURES, "rows": rows}
    (DATA / "lerobot" / f"{a.name}.summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"{a.name}: {len(rows)} episodes, {summary['frames']} frames -> {root}")


if __name__ == "__main__":
    main()
