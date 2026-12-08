"""Correct the action frame of real demos recorded over Wi-Fi before the 7 Dec 2026 fix in real/record_demos.py.

    ~/venv_vla/bin/python real/fix_wifi_action_frame.py            # every raw_real/*/ep_* with link "wifi"
    ~/venv_vla/bin/python real/fix_wifi_action_frame.py --check    # only report, change nothing

Over WebRTC the dog's sportmodestate velocity is already in the body frame. record_demos.py rotated it by the odometry
yaw as if it were in the world frame (as on the DDS link), so every recorded [vx, vy] was turned by the dog's heading
(a different angle per demo and per step). Undoing that rotation, action_xy = R(yaw) * recorded_xy, gives actions that
agree with the odometry finite difference (state[:, :3]) to within 0-2 degrees in every demo. The previous-action part
of the state (state[:, 3:6] = action[t-1]) is rebuilt from the corrected actions; wz was never rotated.

The original arrays are kept in data.npz as action_recorded / state_recorded; meta.json gets "action_frame_fix".
Running it twice changes nothing (demos already marked are skipped).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parents[1] / "training_data" / "raw_real"


def agreement_deg(action, state):
    """Mean rotation (deg) between action[t] and the measured velocity state[t+1, :2], and its spread."""
    f, a = state[1:, :2], action[:-1, :2]
    m = np.linalg.norm(f, axis=1) > 0.08
    if m.sum() < 10:
        return None, None
    z = (f[m, 0] + 1j * f[m, 1]) * np.conj(a[m, 0] + 1j * a[m, 1])
    phi = np.angle(z.sum())
    return float(np.degrees(phi)), float(np.degrees(np.std(np.angle(z * np.exp(-1j * phi)))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for d in sorted(RAW.glob("*/ep_*")):
        mp, dp = d / "meta.json", d / "data.npz"
        if not (mp.exists() and dp.exists()):
            continue
        meta = json.loads(mp.read_text())
        z = dict(np.load(dp))
        if meta.get("link") != "wifi":
            continue
        before = agreement_deg(z["action"], z["state"])
        if meta.get("action_frame_fix"):
            print(f"{d.parent.name}/{d.name}: already fixed, offset {before[0]:+.0f} deg" if before[0] is not None else
                  f"{d.parent.name}/{d.name}: already fixed")
            continue
        yaw = z["pose"][:, 2]
        c, s = np.cos(yaw), np.sin(yaw)
        act = z["action"].copy()
        act[:, 0] = c * z["action"][:, 0] - s * z["action"][:, 1]
        act[:, 1] = s * z["action"][:, 0] + c * z["action"][:, 1]
        st = z["state"].copy()
        st[1:, 3:6] = act[:-1]
        st[0, 3:6] = 0.0
        after = agreement_deg(act, st)
        fmt = lambda r: "n/a" if r[0] is None else f"{r[0]:+5.0f} deg (spread {r[1]:.0f})"  # noqa: E731
        print(f"{d.parent.name}/{d.name}: action vs odometry before {fmt(before)}  after {fmt(after)}")
        if a.check:
            continue
        np.savez_compressed(dp, state=st.astype(np.float32), action=act.astype(np.float32), pose=z["pose"], t=z["t"],
                            action_recorded=z["action"], state_recorded=z["state"])
        meta["action_frame_fix"] = {"date": "2026-12-07", "what": "action[:, :2] rotated by +pose yaw (sportmodestate "
                                    "velocity over WebRTC is body frame; the recorder had rotated it by -yaw); "
                                    "state[:, 3:6] rebuilt", "offset_before_deg": before[0], "offset_after_deg": after[0]}
        mp.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
