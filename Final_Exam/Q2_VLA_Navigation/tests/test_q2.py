"""Q2 tests: instructions and splits, action scaling, observation building, dataset conversion."""
import json

import numpy as np
import pytest

from envs.objects import OBJECTS, SCENES_TEST, SCENES_TRAIN, TEST_TEMPLATES, TRAIN_TEMPLATES, TURN_TEMPLATES, Obj, instruction, sample_objects
from vla.policy import LIMITS, clamp_cmd, prep_image


def test_test_phrasings_never_in_training():
    train = {t.split("{")[0] for t in TRAIN_TEMPLATES + TURN_TEMPLATES}
    for t in TEST_TEMPLATES:
        assert t not in TRAIN_TEMPLATES + TURN_TEMPLATES
        assert t.split("{")[0] not in train


def test_instruction_names_target():
    rng = np.random.default_rng(0)
    o = Obj("box", "red", 0, 0, 0)
    for split in ("train", "test"):
        for _ in range(20):
            s = instruction(o, rng, split)
            assert "red" in s and "box" in s
    assert any(instruction(o, np.random.default_rng(i), "test").startswith(("please", "make", "stop")) for i in range(5))


def test_held_out_scenes_disjoint():
    assert not set(SCENES_TRAIN) & set(SCENES_TEST)


def test_split_seeds_disjoint():
    from collect_sim_demos import SPLITS
    ranges = sorted((base, base + 50000) for _, base, _ in SPLITS.values())
    for (a0, a1), (b0, _) in zip(ranges, ranges[1:]):
        assert a1 <= b0


def test_objects_have_distinct_names_and_spacing():
    rng = np.random.default_rng(1)
    free = rng.uniform(0, 8, (500, 2))
    for _ in range(20):
        objs = sample_objects(rng, free)
        names = [o.name for o in objs]
        assert len(names) == len(set(names))
        assert all(o.color in OBJECTS[o.kind] for o in objs)
        for i, a in enumerate(objs):
            for b in objs[i + 1:]:
                assert np.hypot(a.x - b.x, a.y - b.y) > 1.2


def test_sample_episode_deterministic():
    from envs.vla_scene import edge_dist, sample_episode
    a = sample_episode("csi_simple_room", 3)
    b = sample_episode("csi_simple_room", 3)
    assert a.to_dict() == b.to_dict()
    t = a.objects[a.target]
    assert t.color in a.instruction and t.kind in a.instruction
    assert all(edge_dist(a.start[:2], o) > 0.6 for o in a.objects)


def test_clamp_cmd_limits():
    c = clamp_cmd([1.0, -1.0, 2.0])
    assert np.allclose(c, [LIMITS[0, 1], LIMITS[1, 0], LIMITS[2, 1]])
    assert np.allclose(clamp_cmd([0.1, 0.05, -0.2]), [0.1, 0.05, -0.2])
    assert np.allclose(clamp_cmd([-0.5, 0, 0])[0], -0.10)


def test_prep_image_crops_real_camera_to_sim_format():
    real = np.zeros((720, 1280, 3), np.uint8)
    real[:, 640 - 2:640 + 2] = 255                 # a vertical line at the image centre stays at the centre
    out = prep_image(real)
    assert out.shape == (240, 320, 3)
    assert out[:, 158:162].mean() > out[:, :100].mean()
    sim = np.ones((240, 320, 3), np.uint8)
    assert prep_image(sim) is sim


def test_recorder_pairs_observation_with_following_command():
    from envs.vla_scene import Recorder

    class St:
        def __init__(self, x):
            self.position, self.yaw = np.array([x, 0.0, 0.3]), 0.0

    class Cam:
        rgb = np.zeros((2, 2, 3), np.uint8)

    class Sess:
        x = 0.0

        def state(self):
            return St(self.x)

        def camera(self):
            return Cam()

    s = Sess()
    r = Recorder(s)
    r.tick(np.zeros(3))
    for k in range(3):
        s.x += 0.02                                 # 0.2 m/s for 0.1 s
        r.tick(np.array([0.2, 0.0, 0.1 * (k + 1)]))
    assert len(r) == 3
    assert np.allclose(r.action[1], [0.2, 0, 0.2])
    assert np.allclose(r.state[1][3:], r.action[0])          # state carries the previous command
    assert r.state[2][0] > 0.1                                # measured forward velocity


def test_spl():
    from evaluate import spl
    assert spl(True, 2.0, 2.0) == 1.0
    assert spl(True, 2.0, 4.0) == 0.5
    assert spl(False, 2.0, 2.0) == 0.0
    assert spl(True, 2.0, 1.0) == 1.0


def test_to_lerobot_filters_failed_demos(tmp_path):
    from to_lerobot import raw_episodes
    for i, ok in enumerate([True, False, True]):
        d = tmp_path / f"ep_{i:04d}"
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"instruction": "x", "expert": {"success": ok, "collision": False}}))
    (tmp_path / "ep_0009").mkdir()                           # unfinished episode (no meta.json)
    assert [d.name for d, _ in raw_episodes(tmp_path)] == ["ep_0000", "ep_0002"]
    assert len(list(raw_episodes(tmp_path, keep_failed=True))) == 3


def test_to_lerobot_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    import imageio.v2 as imageio
    import to_lerobot
    raw = tmp_path / "raw_sim" / "train"
    for i in range(2):
        d = raw / f"ep_{i:04d}"
        d.mkdir(parents=True)
        T = 6
        frames = [np.full((240, 320, 3), 40 * k, np.uint8) for k in range(T)]
        imageio.mimwrite(d / "frames.mp4", frames, fps=10, macro_block_size=1)
        np.savez(d / "data.npz", state=np.arange(T * 6, dtype=np.float32).reshape(T, 6),
                 action=np.tile(np.array([0.2, 0.0, 0.1 * i], np.float32), (T, 1)),
                 pose=np.zeros((T, 3), np.float32), t=np.arange(T) * 0.1)
        (d / "meta.json").write_text(json.dumps({"instruction": f"go to the red box {i}", "scene": "s", "split": "train",
                                                 "objects": [{"kind": "box", "color": "red", "x": 1.0, "y": 0.0, "yaw": 0.0, "size": 1.0}],
                                                 "target": 0,
                                                 "expert": {"success": True, "collision": False}}))
    monkeypatch.setattr(to_lerobot, "DATA", tmp_path)
    monkeypatch.setattr(to_lerobot, "Q2", tmp_path)
    monkeypatch.setattr("sys.argv", ["to_lerobot.py", "--name", "t", "--splits", "train"])
    to_lerobot.main()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/t", root=tmp_path / "lerobot" / "t")
    assert ds.num_episodes == 2 and ds.num_frames == 12
    x = ds[7]
    assert x["task"] == "go to the red box 1"
    assert np.allclose(x["action"].numpy(), [0.2, 0.0, 0.1])
    assert np.allclose(x["observation.state"].numpy(), np.arange(6, 12))
    assert tuple(x["observation.images.front"].shape) == (3, 240, 320)


def test_outcome_facing_vs_nearest():
    from envs.vla_scene import outcome_from_pose
    tgt = Obj("box", "red", 1.0, 0.0, 0.0)            # 0.30 m radius: edge 0.70 m from the origin
    side = Obj("box", "blue", 0.0, 0.9, 0.0)          # beside the robot: edge 0.60 m, bearing 90 deg
    r = outcome_from_pose([tgt, side], 0, (0.0, 0.0, 0.0))
    assert r["success"] and not r["wrong_object"] and not r["success_nearest"]
    r = outcome_from_pose([tgt, side], 0, (0.0, 0.0, np.pi / 2))      # now facing the blue box
    assert not r["success"] and r["wrong_object"]
    r = outcome_from_pose([tgt, side], 0, (-1.0, 0.0, 0.0))           # facing the red box but too far
    assert not r["success"] and not r["wrong_object"] and r["target_edge_m"] > 0.75
