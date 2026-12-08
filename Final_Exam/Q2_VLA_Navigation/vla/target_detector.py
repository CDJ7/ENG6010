"""Open-vocabulary target detection for the detector-guided VLA (real/deploy.py --detector).

YOLO-World (yolov8s-worldv2, the open-vocabulary detector of the dog repo's Phase 2 POI detector,
Phase_2_Investigator/perception/poi_detector.py) is given the object names of the room as text classes, e.g.
["red box", "black backpack", "red vacuum", "blue bin"], and finds them in the Go2's full-resolution front camera
image. For the instructed target it returns the best box and its bearing from the camera intrinsics (left positive,
like the yaw rate). All names are detected together so that "red box" competes with "red vacuum" for each object.

The distance comes from the LiDAR, not from the image: target_range() takes the scan points in the body frame
within a few degrees of the bearing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# What YOLO-World is asked to find for each instructed name. Measured on the 46 real L2 demos (last 40% of each,
# conf 0.2): "red box" 0% -> "red storage box" 30% (0% on the other objects' demos); "blue bin" 87% and
# "black backpack" 50-66% as named. The red vacuum (a black shop-vac with a red lid) is not found under any name
# tried (red vacuum, shop vacuum, vacuum cleaner, wet dry vacuum, canister vacuum, black vacuum: 0-2%), so for it
# the VLA drives alone.
ALIASES = {"red box": "red storage box"}
WEIGHTS = Path("/home/linux1/Unitree-Dog-Claude-Dog-/Phase_2_Investigator/weights/yolov8s-worldv2.pt")


@dataclass
class TargetDet:
    name: str
    conf: float
    box: tuple            # x1, y1, x2, y2 in the full image (pixels)
    bearing: float        # rad, left positive (camera optical axis = body x)


class TargetDetector:
    def __init__(self, names, target, conf=0.25, device="cuda", imgsz=640, weights=WEIGHTS):
        from ultralytics import YOLOWorld
        names = [n.strip() for n in names]
        if target not in names:
            names.append(target)
        self.names = names                                          # instructed names (reported)
        self.prompts = [ALIASES.get(n, n) for n in names]           # what the detector is asked for
        self.target, self.conf, self.device, self.imgsz = target, conf, device, imgsz
        self.model = YOLOWorld(str(weights))
        self.model.set_classes(self.prompts)

    def detect(self, rgb, K):
        """All detections in rgb (H, W, 3) RGB; K = 3x3 camera intrinsics of that image."""
        r = self.model.predict(np.ascontiguousarray(rgb[..., ::-1]), conf=self.conf, imgsz=self.imgsz,
                               device=self.device, verbose=False)[0]
        out = []
        fx, cx = float(K[0, 0]), float(K[0, 2])
        for c, p, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            u = 0.5 * (b[0] + b[2])
            out.append(TargetDet(self.names[int(c)], float(p), tuple(float(v) for v in b), float(np.arctan2(cx - u, fx))))
        return out

    def best_target(self, dets):
        t = [d for d in dets if d.name == self.target]
        return max(t, key=lambda d: d.conf) if t else None


def target_range(points_body, bearing, half_width_deg=8.0, max_range=6.0):
    """Nearest LiDAR return (m from the body centre) within +-half_width_deg of the bearing, in front; or None."""
    if points_body is None or len(points_body) == 0:
        return None
    x, y = points_body[:, 0], points_body[:, 1]
    ang = np.arctan2(y, x)
    d = np.hypot(x, y)
    m = (x > 0.05) & (np.abs((ang - bearing + np.pi) % (2 * np.pi) - np.pi) < np.radians(half_width_deg)) & (d < max_range)
    return float(d[m].min()) if m.any() else None
