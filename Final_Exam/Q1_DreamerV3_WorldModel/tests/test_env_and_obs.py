import numpy as np

from dreamer.replay import Replay, obs_vector
from envs.go2_nav_2d import D_MAX, N_RAYS, VX_MAX, VY_MAX, WZ_MAX, Go2Nav2D, NavConfig, action_to_cmd, cmd_to_action


def test_action_scaling_limits():
    cmd = action_to_cmd(np.array([[-1, -1, -1], [1, 1, 1], [0, 0, 0], [5, -5, 5]], float))
    assert np.allclose(cmd[0], [0.0, -VY_MAX, -WZ_MAX])          # vx never negative: never backs blindly
    assert np.allclose(cmd[1], [VX_MAX, VY_MAX, WZ_MAX])
    assert np.allclose(cmd[2], [VX_MAX / 2, 0, 0])
    assert np.allclose(cmd[3], cmd[1] * [1, -1, 1])              # clipped
    assert VX_MAX <= 0.30 and VY_MAX <= 0.15 and WZ_MAX <= 0.5   # project limits (navigation/velocity.py, lab)


def test_action_round_trip():
    a = np.random.default_rng(0).uniform(-1, 1, (100, 3))
    assert np.allclose(cmd_to_action(action_to_cmd(a)), a)
    assert np.allclose(action_to_cmd(a, vy_enabled=False)[:, 1], 0)


def test_observation_dict():
    env = Go2Nav2D(seed=3)
    obs, info = env.reset(seed=3)
    assert obs["lidar"].shape == (N_RAYS,) and obs["lidar"].dtype == np.float32
    assert (obs["lidar"] >= 0).all() and (obs["lidar"] <= D_MAX).all()
    assert obs["goal"].shape == (2,) and obs["goal"][0] > 0 and abs(obs["goal"][1]) <= np.pi
    assert obs["vel"].shape == (3,) and obs["prev_action"].shape == (3,)
    assert np.allclose(obs["prev_action"], 0)
    obs2, r, term, trunc, info = env.step(np.array([0.3, -0.2, 0.5]))
    assert np.allclose(obs2["prev_action"], [0.3, -0.2, 0.5])


def test_goal_in_body_frame():
    env = Go2Nav2D(NavConfig(randomize=False), seed=1)
    env.reset(seed=1)
    env.xy, env.yaw, env.goal = np.array([1.0, 1.0]), np.pi / 2, np.array([1.0, 3.0])
    rho, th = env.goal_body()
    assert np.isclose(rho, 2.0) and np.isclose(th, 0.0, atol=1e-6)          # straight ahead
    env.goal = np.array([0.0, 1.0])
    assert np.isclose(env.goal_body()[1], np.pi / 2, atol=1e-6)             # to the left (CCW +)


def test_lidar_ray_zero_is_ahead():
    env = Go2Nav2D(NavConfig(randomize=False), seed=2)
    env.reset(seed=2)
    blocked = np.zeros((200, 200), bool)
    blocked[:, 150:] = True                          # wall at x = 7.5 m (origin 0, 5 cm cells)
    from envs.world import World
    env.world = World(blocked, np.zeros(2))
    r = env.true_lidar(np.array([5.0, 5.0]), 0.0)
    assert abs(r[0] - 2.5) <= 0.05                   # ahead
    assert r[N_RAYS // 2] == D_MAX                   # behind: nothing within range


def test_obs_vector_layout():
    lid = np.arange(N_RAYS, dtype=np.float32) / 10
    v = obs_vector(lid, np.array([2.0, np.pi / 2]), np.array([0.1, 0.0, 0.2]), np.array([1, 0, -1]))
    assert v.shape == (45,)
    assert np.allclose(v[:N_RAYS], lid)
    assert np.allclose(v[N_RAYS:N_RAYS + 3], [2.0, 1.0, 0.0], atol=1e-6)    # rho, sin, cos
    assert np.allclose(v[-6:], [0.1, 0.0, 0.2, 1, 0, -1])


def test_reward_scales_and_termination():
    env = Go2Nav2D(NavConfig(randomize=False), seed=5)
    env.reset(seed=5)
    total_collide = False
    for _ in range(400):
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0, 0.0]))   # full speed straight ahead
        if term or trunc:
            if info["collided"]:
                assert r <= -9.5
                total_collide = True
            break
        assert abs(r) < 0.1                                                 # dense terms are small
    assert total_collide or info["arrived"] or trunc


def test_replay_windows_and_first_flag():
    R = Replay(capacity=1000, seq_len=8, seed=0)
    for t in range(50):
        R.add_step(np.full(45, t, np.float32), np.zeros(3), float(t), t % 10 == 0, t % 10 == 9)
    b = R.sample(4)
    assert b["obs"].shape == (4, 8, 45)
    assert (b["is_first"][:, 0] == 1).all()
    o = b["obs"][:, :, 0].numpy()
    assert (np.diff(o, axis=1) == 1).all()               # consecutive steps
