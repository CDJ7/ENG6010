"""Helpers shared by the Q1 scripts: paths, seeding, episode recording, fixed evaluation sets, metrics."""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from pathlib import Path

Q1 = Path(__file__).resolve().parents[1]
FINAL = Q1.parent
for p in (str(FINAL), str(Q1)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.paths import cap_threads  # noqa: E402

import numpy as np  # noqa: E402

RESULTS = Q1 / "results"
RUNS = RESULTS / "runs"
DATA = Q1 / "training_data"


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return path


class CsvLog:
    """Append rows (dicts) to a CSV; the header comes from the first row (later keys must match)."""

    def __init__(self, path, append=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a" if append and self.path.exists() else "w", newline="")
        self._w = None
        self._keys = None
        if append and self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path) as f:
                self._keys = next(csv.reader(f))
            self._w = csv.DictWriter(self._f, self._keys, extrasaction="ignore")

    def write(self, row):
        if self._w is None:
            self._keys = list(row)
            self._w = csv.DictWriter(self._f, self._keys, extrasaction="ignore")
            self._w.writeheader()
        self._w.writerow(row)
        self._f.flush()

    def close(self):
        self._f.close()


class EpisodeRecorder:
    """Builds the episode dict (training_data schema) step by step."""

    def __init__(self, world=None, meta=None):
        self.steps = {k: [] for k in ("lidar", "goal", "vel", "prev_action", "action", "reward", "is_first",
                                      "is_last", "is_terminal", "pose")}
        self.world, self.meta = world, dict(meta or {})

    def add(self, obs, action, reward, first, last, terminal, pose):
        s = self.steps
        for k in ("lidar", "goal", "vel", "prev_action"):
            s[k].append(np.asarray(obs[k], np.float32))
        s["action"].append(np.asarray(action, np.float32))
        s["reward"].append(np.float32(reward))
        s["is_first"].append(bool(first))
        s["is_last"].append(bool(last))
        s["is_terminal"].append(bool(terminal))
        s["pose"].append(np.asarray(pose, np.float32))

    def __len__(self):
        return len(self.steps["reward"])

    def finish(self):
        ep = {k: np.stack(v) if k not in ("reward", "is_first", "is_last", "is_terminal") else np.asarray(v)
              for k, v in self.steps.items()}
        if self.world is not None:
            ep["map_blocked"] = np.packbits(self.world.blocked, axis=None)
            ep["map_shape"] = np.asarray(self.world.blocked.shape, np.int32)
            ep["map_origin"] = np.asarray(self.world.origin, np.float32)
            ep["map_res"] = np.float32(self.world.res)
            ep["meta_world"] = np.asarray(self.world.kind + (f":{self.world.base}" if self.world.base else ""))
        for k, v in self.meta.items():
            ep[f"meta_{k}"] = np.asarray(v)
        return ep


def unpack_map(ep):
    shape = tuple(ep["map_shape"])
    return np.unpackbits(ep["map_blocked"])[: shape[0] * shape[1]].reshape(shape).astype(bool), ep["map_origin"]
