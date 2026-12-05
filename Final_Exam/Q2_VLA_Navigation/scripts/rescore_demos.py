"""Recompute the expert outcome of recorded demos with the current success definition
(envs/vla_scene.py: outcome_from_pose) from the final pose in data.npz. The original outcome is kept in
meta["expert"]["as_recorded"]. Idempotent.

    python scripts/rescore_demos.py                # every split under training_data/raw_sim
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
import numpy as np  # noqa: E402

from envs.objects import Obj  # noqa: E402
from envs.vla_scene import outcome_from_pose  # noqa: E402


def rescore(d):
    m = json.loads((d / "meta.json").read_text())
    pose = np.load(d / "data.npz")["pose"][-1]
    objs = [Obj(**o) for o in m["objects"]]
    e = m["expert"]
    keep = {k: e[k] for k in ("expert_reached", "collision", "steps", "stop_point") if k in e}
    e.setdefault("as_recorded", {k: v for k, v in e.items() if k != "as_recorded"})
    m["expert"] = {**outcome_from_pose(objs, m["target"], pose), **keep, "as_recorded": e["as_recorded"],
                   "scored_from": "final recorded pose (data.npz)"}
    (d / "meta.json").write_text(json.dumps(m, indent=1))
    return m["expert"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="unused")
    ap.parse_args()
    tot = {}
    for d in sorted((Q2 / "training_data" / "raw_sim").glob("*/ep_*")):
        if not (d / "meta.json").exists():
            continue
        e = rescore(d)
        t = tot.setdefault(d.parent.name, {"episodes": 0, "success": 0, "success_nearest": 0, "wrong_object": 0,
                                           "success_as_recorded": 0})
        t["episodes"] += 1
        t["success"] += e["success"]
        t["success_nearest"] += e["success_nearest"]
        t["wrong_object"] += e["wrong_object"]
        t["success_as_recorded"] += e["as_recorded"]["success"]
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
