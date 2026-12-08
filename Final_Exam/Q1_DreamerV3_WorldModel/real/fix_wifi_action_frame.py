"""Correct sport_vel_body in real teleop logs recorded over Wi-Fi before the 7 Dec 2026 fix in real/record_teleop.py.

    ~/go2venv/bin/python real/fix_wifi_action_frame.py && ~/go2venv/bin/python real/convert_to_replay.py --force

Over WebRTC the dog's sportmodestate velocity is already in the body frame; record_teleop.py rotated it by the
odometry yaw as if it were in the world frame (as on the DDS link). Undoing that, v_body = R(yaw) * recorded, agrees
with the odometry finite difference (vel_fd) to within 3 degrees in every log. The original array is kept in log.npz
as sport_vel_body_recorded; meta.json gets "action_frame_fix". Logs already marked are skipped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parents[1] / "training_data" / "real_teleop" / "raw"


def offset_deg(v, fd):
    m = np.linalg.norm(fd[1:, :2], axis=1) > 0.08
    if m.sum() < 10:
        return None
    z = (fd[1:, 0][m] + 1j * fd[1:, 1][m]) * np.conj(v[:-1, 0][m] + 1j * v[:-1, 1][m])
    return float(np.degrees(np.angle(z.sum())))


def main():
    for d in sorted(RAW.glob("*_ep*")):
        mp, lp = d / "meta.json", d / "log.npz"
        if not (mp.exists() and lp.exists()):
            continue
        meta = json.loads(mp.read_text())
        if meta.get("link") != "wifi" or meta.get("action_frame_fix"):
            continue
        z = dict(np.load(lp))
        v, yaw = z["sport_vel_body"], z["pose"][:, 2]
        c, s = np.cos(yaw), np.sin(yaw)
        fixed = v.copy()
        fixed[:, 0] = c * v[:, 0] - s * v[:, 1]
        fixed[:, 1] = s * v[:, 0] + c * v[:, 1]
        before, after = offset_deg(v, z["vel_fd"]), offset_deg(fixed, z["vel_fd"])
        z["sport_vel_body_recorded"], z["sport_vel_body"] = v, fixed.astype(v.dtype)
        np.savez_compressed(lp, **z)
        meta["action_frame_fix"] = {"date": "2026-12-07", "what": "sport_vel_body[:, :2] rotated by +pose yaw "
                                    "(body frame over WebRTC; the recorder had rotated it by -yaw)",
                                    "offset_before_deg": before, "offset_after_deg": after}
        mp.write_text(json.dumps(meta, indent=1))
        print(f"{d.name}: offset vs odometry {before} -> {after} deg")


if __name__ == "__main__":
    main()
