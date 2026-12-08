"""The real Go2 over the lab router's Wi-Fi/LAN (WebRTC, the dog at e.g. 192.168.0.10), behind the same interface
as the dog repo's `real_robot.session.Go2Link` (Ethernet / DDS), so `RealGo2Session(WifiLink(...))` works in every
Final_Exam script unchanged.

This is the connection the dog repo's real runs use (`Phase_2_Investigator/scripts/real_mission.py --ip ...`):
Test 2's `real_go2.sources.WebRTCLink` (video, sport commands) + go2_stream's `main_wifi.WifiLidar` (LiDAR voxel
map and odometry, both in the odometry frame). Nothing in the dog repo is changed; it is imported only.

  Go2Link method   here
  pose()           rt/utlidar/robot_pose over WebRTC (x, y, z, yaw), the frame the LiDAR map is in
  cloud()          the LiDAR voxel map (odometry frame). The map arrives at a few Hz; while it is fresh
                   (< map_max_age_s) it is handed out again every repeat_s so the session's 0.5 s cloud
                   window never runs empty between messages. A stale map is never repeated.
  frame()          front camera over the WebRTC video track (RGB)
  move()/halt()    Test 1's Teleop on the WebRTC sport client (same limits, dead-man and StopMove watchdog
                   as Go2Link), only when control=True
  state.sport      rt/lf/sportmodestate (velocity, yaw_speed) for the recorders' measured action

Differences from the Ethernet link, stated in each output's meta: the LiDAR is the dog's accumulated voxel map
(~5 cm voxels), not the per-scan rt/utlidar/cloud_deskewed; taking over with the Unitree remote is not detected
here (the remote still overrides the dog; a key in the terminal stops the script).
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

from common.paths import GO2_STREAM

log = logging.getLogger("wifi_link")
FLOOR_CLEAR = 0.10      # m: voxel-map points lower than this above the floor are dropped (see WifiLink.cloud)
CEILING = 0.60          # m: points higher than this above the floor are dropped (DreamerV3's band is 0.12-0.60 m;
                        # SafetyLayer's 0.70 stopped the dog for a 0.68 m overhang it could never hit)
BODY_HEIGHT = 0.31      # body centre above the floor when standing (real_go2.yaml world.body_height_m)
KEY_SPEED = 0.40        # m/s forward for laptop-keyboard driving (hard cap 0.6 in go2_stream/config.yaml)


def _import_wifi_modules():
    """main_wifi (and through it Test2's real_go2.sources) put go2_stream and Test2 at the FRONT of sys.path;
    their `perception`, `sim`, `config`, `mapping` would shadow Phase 2 / Final_Exam modules imported later.
    Import them, then move those entries to the end of sys.path."""
    before = list(sys.path)
    if str(GO2_STREAM) not in sys.path:
        sys.path.append(str(GO2_STREAM))
    import main_wifi
    from main_wifi import WifiLidar
    from real_go2.sources import WebRTCLink
    import teleop
    added = [p for p in sys.path if p not in before]
    sys.path[:] = [p for p in sys.path if p not in added] + added
    global _MAIN_WIFI
    _MAIN_WIFI = main_wifi
    return WebRTCLink, WifiLidar, teleop, main_wifi.Guard


_MAIN_WIFI = None


class _SportState:
    """`.sport.get()` like go2_stream.lidar.StateSource: (message with .velocity / .yaw_speed, seq, stamp)."""

    def __init__(self, link):
        self._link = link

    def get(self):
        d, t = self._link._sport
        if d is None:
            return None, 0, 0.0
        try:
            msg = SimpleNamespace(velocity=[float(v) for v in d["velocity"]], yaw_speed=float(d["yaw_speed"]),
                                  position=[float(v) for v in d["position"]],
                                  imu_state=SimpleNamespace(rpy=[float(v) for v in d["imu_state"]["rpy"]]))
        except (KeyError, TypeError, ValueError):
            return None, 0, 0.0
        return msg, 0, t


class WifiLink:
    """The real Go2 over WebRTC (dog in STA mode on the router). control=False: sensors only, nothing can move."""

    name = "wifi"

    def __init__(self, ip="192.168.0.10", max_speed=0.30, stand=True, control=True, aes_key=None,
                 map_max_age_s=1.0, repeat_s=0.25, keyboard=False, ceiling=CEILING,
                 avoidance_off=False):
        """keyboard=True: drive from the laptop with Test 1's keys (W/S fwd/back, A/D strafe, Q/E turn, SPACE stop,
        R stand, F down, ESC end), as in go2_stream/main_wifi.py: KEY_SPEED (0.40 m/s), the 10 cm LiDAR
        proximity guard on every command, pynput listener (X11; keys are global while it runs)."""
        import yaml
        WebRTCLink, WifiLidar, g2tele, Guard = _import_wifi_modules()
        cfg = yaml.safe_load((GO2_STREAM / "config.yaml").read_text())
        log.info("WebRTC to %s ...", ip)
        # normal_mode=True switches the dog to the 'normal' motion mode (it may stand up): only when we drive.
        self.rtc = WebRTCLink(ip=ip, aes_key=aes_key or os.environ.get("GO2_AES_KEY"), normal_mode=control)
        self.wl = WifiLidar(self.rtc)
        t0 = time.monotonic()                           # video needs a keyframe before the first decodable frame
        while self.rtc.frames.get()[0] is None and time.monotonic() - t0 < 15.0:
            time.sleep(0.1)
        if self.rtc.frames.get()[0] is None:
            log.warning("No camera frame from the dog after 15 s (LiDAR / odometry may still work)")
        self.map_max_age_s, self.repeat_s = float(map_max_age_s), float(repeat_s)
        self.ceiling = float(ceiling)   # m above the floor; Q2 deploy uses 0.50 (ghost points at 0.53-0.58 m, 7 Dec)
        self._seq, self._last_out = -1, 0.0
        self.state = SimpleNamespace(sport=_SportState(self.rtc))
        self.manual = threading.Event()
        self.tele = None
        self._restore_avoidance = False
        if not control:
            return
        c = cfg["control"]
        self.tele = g2tele.Teleop(c, client=self.rtc.sport_client, max_speed=None)
        self.tele.limits = (min(max_speed, c["hard_cap_vx"]), min(0.15, c["hard_cap_vy"]), min(0.8, c["hard_cap_vyaw"]))
        self.keyboard = bool(keyboard)
        if self.keyboard:                               # main_wifi.py's slow preset + LiDAR guard
            v = KEY_SPEED                               # main_wifi's "medium" preset (slow 0.25 was too slow to collect)
            self.tele.limits = (min(v, c["hard_cap_vx"]), min(0.75 * v, c["hard_cap_vy"]), min(1.2, c["hard_cap_vyaw"]))
            self.tele.velocity_filter = Guard(self.wl, cfg["proximity_guard"])
        else:
            self.tele.on_manual_input = lambda key: self.manual.set()
        # keyboard=False: the stop key is RealGo2Session.keys (any key in the terminal)
        self.tele.start(use_keyboard=self.keyboard)
        if stand:
            # Over WebRTC the sport requests are fire-and-forget: sent back to back, BalanceStand arrives while StandUp
            # is still running and is lost, leaving the dog in the locked StandUp pose, which ignores Move (seen on the
            # dog 6 Dec: 20 s of Move commands, 1 cm of motion). So: one at a time, with time for each to finish.
            sc = self.rtc.sport_client
            sc.StopMove()
            time.sleep(0.5)
            sc.StandUp()
            time.sleep(2.5)
            sc.BalanceStand()
            time.sleep(2.0)
        if avoidance_off:
            # The Go2's built-in obstacle avoidance stops far from objects and cannot be tuned; the dog repo's
            # main_wifi.py switches it off while it drives (Phase 2's safety layer is the obstacle stop instead) and
            # restores it on exit. Same here: off for this link, back on in close().
            was_on = _MAIN_WIFI.builtin_avoidance(self.rtc)
            if was_on and _MAIN_WIFI.builtin_avoidance(self.rtc, False):
                self._restore_avoidance = True
                log.info("Built-in obstacle avoidance OFF while this link is open (restored on close)")
            elif was_on:
                log.warning("Could not switch the built-in obstacle avoidance off: it may stop the dog early")
            else:
                log.info("Built-in obstacle avoidance was already off (state read: %s)", was_on)

    def now(self):
        return time.monotonic()

    def pose(self):
        """(x, y, z, yaw, stamp) in the odometry frame, or None."""
        with self.wl._lock:
            p, t = self.wl._pose, self.wl._pose_t
        if p is None:
            return None
        return float(p[0]), float(p[1]), float(p[2]), float(p[3]), t

    def _drop_floor(self, pts):
        """The voxel map's floor is thick: floor voxels reach ~8 cm above the floor (measured on the dog, 6 Dec).
        Phase 2's SafetyLayer counts points from 4 cm up as obstacles (made for the per-scan Ethernet cloud), so
        it saw the floor around the dog as an obstacle and blocked all forward motion. Drop everything below
        FLOOR_CLEAR above the floor, as the dog repo does for this map (proximity_guard z_min -0.20 = 11 cm)."""
        p = self.pose()
        if p is None:
            return pts
        h = pts[:, 2] - (p[2] - BODY_HEIGHT)
        return pts[(h >= FLOOR_CLEAR) & (h <= self.ceiling)]

    def cloud(self):
        """(points (N, 3) odometry frame, stamp): a new map, or the current one again every repeat_s while fresh."""
        pts, seq, t = self.wl.get()
        now = time.monotonic()
        if pts is None or now - t > self.map_max_age_s:
            return None
        if seq != self._seq:
            self._seq, self._last_out = seq, now
            return self._drop_floor(np.asarray(pts, float)), t
        if now - self._last_out >= self.repeat_s:
            self._last_out = now
            return self._drop_floor(np.asarray(pts, float)), now
        return None

    def frame(self):
        """(RGB image, stamp) or None."""
        import cv2
        img, seq, stamp = self.rtc.frames.get()
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), stamp

    def move(self, vx, vy, wz):
        if self.tele is not None:
            self.tele.set_autonomy(vx, vy, wz)

    def halt(self):
        if self.tele is not None:
            self.tele.clear_autonomy()

    def advance(self, dt):
        time.sleep(max(0.0, dt))

    def takeover(self):
        return self.manual.is_set() or (self.tele is not None and self.tele.quit_event.is_set())

    def close(self):
        if self.tele is not None:
            self.tele.clear_autonomy()
            self.tele.shutdown()                        # always ends with StopMove
        if self._restore_avoidance:
            ok = _MAIN_WIFI.builtin_avoidance(self.rtc, True)
            log.info("Built-in obstacle avoidance restored: %s", ok)
        try:
            self.rtc.close()
        except Exception as e:                          # noqa: BLE001
            log.warning("WebRTC close: %s", e)


def add_wifi_args(ap):
    ap.add_argument("--ip", default="192.168.0.10", help="--link wifi: the dog's address on the lab router")
    ap.add_argument("--aes-key", help="--link wifi: only for Go2 firmware >= 1.1.15 (or set GO2_AES_KEY)")


class QuietTTY:
    """While driving with the keyboard: no echo / line buffering in this terminal, and typed keys discarded at
    the end, so W/A/S/D... do not pile up into the next prompt."""

    def __enter__(self):
        import termios
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        if self.fd is not None:
            self.old = termios.tcgetattr(self.fd)
            new = termios.tcgetattr(self.fd)
            new[3] &= ~(termios.ECHO | termios.ICANON)
            termios.tcsetattr(self.fd, termios.TCSADRAIN, new)
        return self

    def __exit__(self, *exc):
        import termios
        if self.fd is not None:
            termios.tcflush(self.fd, termios.TCIFLUSH)
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False


KEY_HELP = ("LAPTOP DRIVING (keys work in any window while recording):\n"
            "  W/S forward/back   A/D strafe left/right   Q/E turn left/right   SPACE stop\n"
            "  R stand up   F stand down   ESC = STOP RECORDING   (the remote, if paired, still overrides)")
