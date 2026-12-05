"""MP4 (H.264, via imageio-ffmpeg's bundled ffmpeg) and GIF writers, plus small drawing helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def write_mp4(frames, path, fps=10):
    import imageio.v2 as imageio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, pixelformat="yuv420p",
                           macro_block_size=8)
    for f in frames:
        h, wd = f.shape[:2]
        f = f[: h - h % 8, : wd - wd % 8]
        w.append_data(np.ascontiguousarray(f))
    w.close()
    return path


def write_gif(frames, path, fps=10, every=2, width=480):
    import cv2
    import imageio.v2 as imageio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for f in list(frames)[::every]:
        h, w = f.shape[:2]
        out.append(cv2.resize(f, (width, int(h * width / w)), interpolation=cv2.INTER_AREA))
    imageio.mimsave(str(path), out, duration=every / fps, loop=0)
    return path


def put_text(img, lines, org=(8, 22), scale=0.55, color=(255, 255, 255), bg=(0, 0, 0)):
    import cv2
    x, y = org
    for ln in lines:
        (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + 5), bg, -1)
        cv2.putText(img, ln, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += th + 10
    return img
