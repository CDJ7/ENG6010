import numpy as np

from dreamer.replay import Replay, episode_obs_vector
from envs.go2_nav_2d import action_to_cmd
from real.convert_to_replay import convert, goal_in_odom


def fake_log(T=60, v=0.2, yaw=0.3):
    t = np.arange(T) * 0.1
    x = 1.0 + v * t * np.cos(yaw)
    y = 2.0 + v * t * np.sin(yaw)
    pose = np.stack([x, y, np.full(T, yaw)], -1)
    vel = np.tile([v, 0.0, 0.0], (T, 1))
    return {"t": t, "pose": pose, "sport_vel_body": vel, "vel_fd": vel, "lidar36": np.full((T, 36), 2.0),
            "scan360": np.full((T, 360), np.nan)}


def test_goal_in_odom():
    g = goal_in_odom((1.0, 1.0, np.pi / 2), (2.0, 1.0))      # 2 m ahead (+y), 1 m left (-x)
    assert np.allclose(g, [0.0, 3.0])


def test_convert_arrival_and_schema():
    log = fake_log()
    ep = convert(log, {"session": "s1", "goal_fwd_left_m": [1.0, 0.0]})
    T = len(ep["reward"])
    assert ep["is_first"][0] and ep["is_first"].sum() == 1
    assert ep["is_last"][-1] and ep["is_terminal"][-1]              # arrived -> terminal
    assert np.hypot(*(ep["goal_odom"] - ep["pose"][-1, :2])) <= 0.35 + 1e-6
    assert ep["reward"][-1] > 9                                       # arrival bonus
    assert np.allclose(ep["action"][0], 0) and np.allclose(ep["prev_action"], ep["action"])
    assert np.allclose(action_to_cmd(ep["action"][1:])[:, 0], 0.2, atol=1e-5)   # measured velocity -> action
    assert np.allclose(ep["reward"][1:-1], 0.02 - 0.005, atol=1e-4)  # progress 0.02 m per step
    for k in ("lidar", "goal", "vel", "prev_action", "action"):
        assert len(ep[k]) == T
    assert episode_obs_vector(ep).shape == (T, 45)
    R = Replay(capacity=1000, seq_len=8)
    R.add_episode(ep)
    assert len(R) == T


def test_convert_collision_and_no_goal():
    log = fake_log(T=40)
    ep = convert(log, {"session": "s1", "goal_fwd_left_m": [5.0, 0.0], "collision_t": 2.0})
    assert ep["is_terminal"][-1] and ep["reward"][-1] < -9 and len(ep["reward"]) == 21
    ep2 = convert(log, {"session": "s1"})                             # goal = trajectory end
    assert np.allclose(ep2["goal_odom"], log["pose"][-1, :2])
