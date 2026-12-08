"""Live operator view for real/deploy.py (OpenCV window, also recorded to results/deploy/<run>/gui.mp4).

Left: the dog's front camera at full resolution with the detector's boxes (the instructed target in green, other
named objects in orange) and the target bearing. Right: top-down view in the body frame (dog at the bottom,
forward = up, 0.5 m grid): LiDAR points the safety layer uses, the 0.40 m stop line and the 0.90 m slow line of the
safety corridor, the target estimate (detector bearing + LiDAR range), and the paths: blue = the VLA's plan (the rest of
its latest 50-step chunk, integrated), yellow = the controller's command (VLA, detector steering, search or operator)
held 3 s, white = what is actually sent after the safety layer, held 3 s; green = straight to the target. Bottom: mission, mode, every number sent to the dog, the state the VLA receives, latencies.

Keys (window focused): SPACE or ESC = stop the dog and end the run.
W/S forward/back, A/D strafe, Q/E turn = operator take-over: autonomy ends (the run is marked as a take-over) and
each key press drives the dog for 0.35 s through the same safety layer; ESC ends.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

W, H = 1280, 720
CAM_W, CAM_H = 800, 450
TOP_W, TOP_H = 480, 450
SCALE = 80.0                     # px per metre in the top-down view
ORIGIN = (TOP_W // 2, TOP_H - 40)
KEYS = {ord("w"): (0.30, 0.0, 0.0), ord("s"): (-0.10, 0.0, 0.0), ord("a"): (0.0, 0.15, 0.0),
        ord("d"): (0.0, -0.15, 0.0), ord("q"): (0.0, 0.0, 0.5), ord("e"): (0.0, 0.0, -0.5)}


def arc(cmd, seconds=3.0, dt=0.1):
    """Body-frame path of a constant (vx, vy, wz) command, or of a (k, 3) sequence of commands (one per dt)."""
    cmd = np.asarray(cmd, float)
    seq = cmd if cmd.ndim == 2 else np.repeat(cmd[None], int(seconds / dt), 0)
    x = y = th = 0.0
    pts = [(0.0, 0.0)]
    for vx, vy, wz in seq:
        x += (vx * np.cos(th) - vy * np.sin(th)) * dt
        y += (vx * np.sin(th) + vy * np.cos(th)) * dt
        th += wz * dt
        pts.append((x, y))
    return np.array(pts)


def to_px(xy):
    """Body frame (x forward, y left) -> top-down pixels."""
    xy = np.atleast_2d(xy)
    return np.c_[ORIGIN[0] - xy[:, 1] * SCALE, ORIGIN[1] - xy[:, 0] * SCALE].astype(np.int32)


class DeployGUI:
    def __init__(self, title="Go2 VLA deploy", show=True):
        self.title, self.show = title, show
        self.frames = []
        self.manual_cmd, self.manual_until, self.manual = np.zeros(3), 0.0, False
        if show:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, W, H)

    def keys(self):
        """Poll the window. Returns 'stop', 'manual' (a drive key) or None."""
        if not self.show:
            return None
        k = cv2.waitKey(1) & 0xFF
        if k in (27, 32):
            return "stop"
        if k in KEYS:
            self.manual = True
            self.manual_cmd = np.array(KEYS[k], float)
            self.manual_until = time.monotonic() + 0.35
            return "manual"
        return None

    def manual_command(self):
        return self.manual_cmd.copy() if time.monotonic() < self.manual_until else np.zeros(3)

    def render(self, rgb, info):
        img = np.zeros((H, W, 3), np.uint8)
        # camera
        cam = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sx, sy = CAM_W / cam.shape[1], CAM_H / cam.shape[0]
        cam = cv2.resize(cam, (CAM_W, CAM_H))
        for d in info.get("dets", []):
            x1, y1, x2, y2 = d.box
            p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
            col = (0, 220, 0) if d.name == info.get("target") else (0, 140, 255)
            cv2.rectangle(cam, p1, p2, col, 2)
            cv2.putText(cam, f"{d.name} {d.conf:.2f}", (p1[0], max(14, p1[1] - 4)), 0, 0.5, col, 1, cv2.LINE_AA)
        if info.get("bearing") is not None:
            K = info["K"]
            u = int((K[0, 2] - np.tan(info["bearing"]) * K[0, 0]) * sx)
            cv2.line(cam, (u, 0), (u, CAM_H), (0, 220, 0), 1)
        cv2.putText(cam, f"mode: {info.get('mode', '?').upper()}", (10, 28), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if info.get("dry_run"):
            cv2.putText(cam, "DRY RUN - NOTHING SENT TO THE DOG", (10, 60), 0, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        img[:CAM_H, :CAM_W] = cam
        # top-down
        top = np.full((TOP_H, TOP_W, 3), 25, np.uint8)
        for m in np.arange(-3, 6.01, 0.5):
            cv2.line(top, tuple(to_px([[m, -4]])[0]), tuple(to_px([[m, 4]])[0]), (45, 45, 45), 1)
            cv2.line(top, tuple(to_px([[-1, m]])[0]), tuple(to_px([[6, m]])[0]), (45, 45, 45), 1)
        hw, nose = 0.155 + 0.08, 0.35
        for d, col in ((0.40, (0, 0, 200)), (0.90, (0, 140, 255))):
            cv2.rectangle(top, tuple(to_px([[nose + d, hw]])[0]), tuple(to_px([[nose, -hw]])[0]), col, 1)
        pts = info.get("points_body")
        if pts is not None and len(pts):
            for q in to_px(pts[:, :2]):
                if 0 <= q[0] < TOP_W and 0 <= q[1] < TOP_H:
                    top[q[1], q[0]] = (200, 200, 200)
        cv2.rectangle(top, tuple(to_px([[0.35, 0.155]])[0]), tuple(to_px([[-0.35, -0.155]])[0]), (255, 255, 0), 2)
        for key, col in (("plan", (255, 120, 0)), ("ctrl", (0, 220, 255)), ("sent", (255, 255, 255))):
            if info.get(key) is not None:
                cv2.polylines(top, [to_px(arc(info[key]))], False, col, 2, cv2.LINE_AA)
        if info.get("target_xy") is not None:
            t = info["target_xy"]
            cv2.line(top, tuple(to_px([[0, 0]])[0]), tuple(to_px([t])[0]), (0, 220, 0), 1, cv2.LINE_AA)
            cv2.circle(top, tuple(to_px([t])[0]), 7, (0, 220, 0), 2)
        cv2.putText(top, "top-down (body frame, 0.5 m grid)", (8, 18), 0, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(top, "blue: VLA plan (rest of its 5 s chunk)", (8, 36), 0, 0.45, (255, 120, 0), 1, cv2.LINE_AA)
        cv2.putText(top, "yellow: controller cmd 3 s  white: sent 3 s", (8, 52), 0, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(top, "green: target (detector bearing + LiDAR)", (8, 68), 0, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
        img[:TOP_H, CAM_W:] = top
        # text
        f = lambda v: "-" if v is None else ("[" + ", ".join(f"{x:+.2f}" for x in v) + "]")  # noqa: E731
        lines = [f"MISSION: \"{info.get('instruction', '')}\"   target: {info.get('target', '-')}   t = {info.get('t', 0):.1f} s   "
                 f"{'OPERATOR TAKE-OVER' if self.manual else ''}",
                 f"VLA [vx vy wz]: {f(info.get('cmd'))}  +speed floor: {f(info.get('cmd_comp'))}  "
                 f"controller ({info.get('mode', '?')}): {f(info.get('ctrl'))}  -> SENT TO DOG: {f(info.get('sent'))}"
                 + ("  SAFETY CHANGED IT" if info.get("intervention") else ""),
                 f"VLA state input [vel_x vel_y vel_wz prev_vx prev_vy prev_wz]: {f(info.get('state'))}",
                 f"target: {'seen' if info.get('bearing') is not None else 'not seen'}"
                 + (f"  bearing {np.degrees(info['bearing']):+.0f} deg" if info.get("bearing") is not None else "")
                 + (f"  LiDAR range {info['range']:.2f} m" if info.get("range") is not None else "")
                 + f"   safety: front gap {info.get('front', float('nan')):.2f} m, nearest {info.get('nearest', float('nan')):.2f} m",
                 f"latency: VLA {1000 * info.get('lat_vla', 0):.0f} ms  detector {1000 * info.get('lat_det', 0):.0f} ms   "
                 f"keys: SPACE/ESC stop   W/S/A/D/Q/E take over"]
        for i, s in enumerate(lines):
            cv2.putText(img, s, (10, CAM_H + 40 + 50 * i), 0, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
        if info.get("result"):
            cv2.putText(img, f"RESULT: {info['result']}", (10, H - 10), 0, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
        if self.show:
            cv2.imshow(self.title, img)
        self.frames.append(cv2.cvtColor(cv2.resize(img, (960, 540)), cv2.COLOR_BGR2RGB))
        return img

    def close(self):
        if self.show:
            cv2.destroyWindow(self.title)
            cv2.waitKey(1)
