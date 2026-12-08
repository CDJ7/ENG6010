"""Run a fine-tuned SmolVLA checkpoint as a 10 Hz velocity controller (sim evaluation and the real dog).

    ctl = SmolVLAController("results/train/<run>/checkpoints/last/pretrained_model", n_action_steps=10)
    ctl.reset()
    vx, vy, wz = ctl.act(rgb_uint8_HxWx3, state6, "go to the red box")

The policy predicts a chunk of 50 future commands (5 s at 10 Hz) from one image + state + instruction; the
controller executes the first `n_action_steps` of each chunk, then predicts again (receding horizon). Fewer
steps per chunk = more reactive but more inference calls. Commands are clamped to the project limits
(vx -0.1..0.3 m/s, vy +-0.15 m/s, wz +-0.5 rad/s) here, before any safety layer.
"""
from __future__ import annotations

import time

import numpy as np

LIMITS = np.array([[-0.10, 0.30], [-0.15, 0.15], [-0.50, 0.50]])


def prep_image(rgb, size=(320, 240)):
    """Centre-crop to 4:3 and resize to the sim camera's 320 x 240 (the real Go2 front camera is 16:9)."""
    h, w = rgb.shape[:2]
    if (w, h) == size:
        return rgb
    import cv2
    tw = int(round(h * size[0] / size[1]))
    if tw < w:
        x0 = (w - tw) // 2
        rgb = rgb[:, x0:x0 + tw]
    return cv2.resize(np.ascontiguousarray(rgb), size, interpolation=cv2.INTER_AREA)


def clamp_cmd(cmd):
    cmd = np.asarray(cmd, float)
    return np.clip(cmd, LIMITS[:, 0], LIMITS[:, 1])


class SmolVLAController:
    def __init__(self, path, n_action_steps=10, device="cpu", image_key="observation.images.front"):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        self.torch = torch
        self.policy = SmolVLAPolicy.from_pretrained(str(path)).to(device)
        self.policy.config.n_action_steps = int(n_action_steps)
        self.policy.config.device = device
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=str(path),
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.device, self.image_key = device, image_key
        self.calls, self.chunk_times, self.step_times = 0, [], []
        # Keep the whole predicted chunk (chunk_size steps, normalised) for display: the policy executes only the
        # first n_action_steps of it, but the rest is what it "plans" to do next. Read-only: same tensor returned.
        self._chunk, self.chunk_age = None, 0
        orig = self.policy._get_action_chunk

        def _keep(batch, **kw):
            c = orig(batch, **kw)
            self._chunk = c.detach()
            return c
        self.policy._get_action_chunk = _keep

    def reset(self):
        self.policy.reset()
        self._chunk, self.chunk_age = None, 0

    def plan(self):
        """The rest of the latest predicted chunk, (k, 3) in m/s, m/s, rad/s (clamped), starting with the command
        executed next; None before the first chunk."""
        if self._chunk is None:
            return None
        with self.torch.no_grad():
            c = self.post(self._chunk.clone())
        c = c.squeeze(0).cpu().numpy()[:, :3]
        return clamp_cmd(c[self.chunk_age:])

    def act(self, rgb, state, task):
        from lerobot.policies.utils import prepare_observation_for_inference
        t0 = time.perf_counter()
        n_before = len(self.policy._queues["action"]) if getattr(self.policy, "_queues", None) else 0
        obs = prepare_observation_for_inference({self.image_key: np.ascontiguousarray(prep_image(rgb)),
                                                 "observation.state": np.asarray(state, np.float32)},
                                                self.torch.device(self.device), task=task)
        with self.torch.no_grad():
            a = self.policy.select_action(self.pre(obs))
            a = self.post(a)
        a = a.squeeze(0).cpu().numpy() if hasattr(a, "cpu") else np.asarray(a).squeeze(0)
        dt = time.perf_counter() - t0
        self.step_times.append(dt)
        if n_before == 0:
            self.chunk_times.append(dt)
            self.chunk_age = 0
        self.chunk_age += 1
        self.calls += 1
        return clamp_cmd(a[:3])

    def latency(self):
        st, ch = np.array(self.step_times), np.array(self.chunk_times)
        return {"calls": self.calls, "chunk_calls": len(ch),
                "chunk_ms_mean": round(float(1000 * ch.mean()), 1) if len(ch) else None,
                "chunk_ms_p95": round(float(1000 * np.percentile(ch, 95)), 1) if len(ch) else None,
                "step_ms_mean": round(float(1000 * st.mean()), 1) if len(st) else None}
