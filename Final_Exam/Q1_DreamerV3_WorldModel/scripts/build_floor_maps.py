"""Rasterise the simulator environments into 5 cm occupancy maps (training_data/floor_maps/<env>.npz).

    python scripts/build_floor_maps.py            # training houses + held-out buildings

Training (2-D twin): csi_simple_room, scenesmith_house_185, scenesmith_house_186.
Held-out (MuJoCo evaluation only): csi_office, csi_apartment, csi_warehouse.
The map is every colliding box / cylinder of the MuJoCo model between 0.05 and 0.60 m high (envs/go2_nav_mujoco.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import cap_threads  # noqa: E402

cap_threads()
import numpy as np  # noqa: E402

from envs.go2_nav_mujoco import HELDOUT_ENVS, load_or_build_map  # noqa: E402
from envs.world import MAP_DIR, TRAIN_HOUSES  # noqa: E402

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic); kept for the uniform CLI")
    a = ap.parse_args()
    for env in (*TRAIN_HOUSES, *HELDOUT_ENVS):
        f = MAP_DIR / f"{env}.npz"
        if a.rebuild and f.exists():
            f.unlink()
        b, o = load_or_build_map(env)
        print(f"{env}: {b.shape[1] * 0.05:.1f} x {b.shape[0] * 0.05:.1f} m, free {np.mean(~b):.2f}, origin {o.round(2)}")
