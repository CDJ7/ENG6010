"""MP4 (H.264, via imageio-ffmpeg's bundled ffmpeg) and GIF writers, plus small drawing helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class FrameStore:
    """A list of RGB frames kept JPEG-compressed in memory (~50 KB instead of ~2 MB per 1296 x 480 frame), so long
    videos do not exhaust RAM. Supports append, len, [k] (negative too) and iteration (decoded on the fly)."""

    def __init__(self, quality=93):
        self._buf, self.q = [], quality

    def append(self, img):
        import cv2
        ok, b = cv2.imencode(".jpg", np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, self.q])
        self._buf.append(b)

    def __len__(self):
        return len(self._buf)

    def __getitem__(self, k):
        import cv2
        return np.ascontiguousarray(cv2.imdecode(self._buf[k], cv2.IMREAD_COLOR)[..., ::-1])

    def __iter__(self):
        for k in range(len(self._buf)):
            yield self[k]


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
    for i, f in enumerate(frames):
        if i % every:
            continue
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
