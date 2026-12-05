"""Open-loop ("dream") prediction error of a trained world model.

The model filters `--context` real steps with the posterior, then imagines the next steps with the PRIOR only,
fed the actions that were really taken; the decoder's LiDAR / goal predictions are compared with what really
happened. Error as a function of rollout step shows compounding model error (Q1.3).

    python scripts/openloop.py --make-testset --ckpt results/runs/main_s0/final.pt     # fixed test sequences
    python scripts/openloop.py --ckpt results/runs/main_s0/final.pt --horizon 50        # errors -> json
    python scripts/openloop.py --ckpt ... --episodes training_data/real_teleop/*.npz --tag real

The test set (results/openloop/testset/*.npz) is collected once in held-out 2-D worlds (seeds 20000+) with the
main policy plus exploration noise, and is the same for every model compared, so ablations are comparable.
Writes results/openloop/<tag>.json: per-step mean absolute LiDAR error (m), goal-distance error (m), reward
error, and the number of sequences per step.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import RESULTS, cap_threads, seed_all, write_json  # noqa: E402

cap_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dreamer.replay import episode_obs_vector, load_episode, save_episode  # noqa: E402

OUT = RESULTS / "openloop"
TESTSET = OUT / "testset"


def load_agent(ckpt):
    from dreamer.agent import Agent, AgentConfig
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    ag = Agent(AgentConfig(**ck["cfg"]))
    ag.load_state_dict(ck["state"])
    ag.eval()
    return ag


@torch.no_grad()
def dream(agent, ep, start, context, horizon):
    """Filter steps [start, start+context) and imagine [start+context, start+context+horizon).
    Returns (decoded obs (H, D), true obs (H, D), predicted rewards (H,), true rewards (H,))."""
    obs = torch.as_tensor(episode_obs_vector(ep))[None]
    act = torch.as_tensor(ep["action"], dtype=torch.float32)[None]
    first = torch.as_tensor(ep["is_first"], dtype=torch.float32)[None].clone()
    first[:, start] = 1.0
    sl = slice(start, start + context)
    post, _ = agent.rssm.observe(agent.encoder(obs[:, sl]), act[:, sl], first[:, sl])
    last = post.index(-1)
    fut = slice(start + context, start + context + horizon)
    states = agent.rssm.imagine_open_loop(last, act[:, fut], sample=False)
    feat = agent.rssm.feat(states)[0]
    pred = agent.decoder.predict(feat).numpy()
    rpred = agent.reward.predict(feat).numpy() / agent.cfg.reward_scale
    return pred, obs[0, fut].numpy(), rpred, np.asarray(ep["reward"][fut], np.float32)


def open_loop_errors(agent, episodes, context=10, horizon=50, stride=25):
    H = horizon
    lid = np.zeros(H)
    goal = np.zeros(H)
    rew = np.zeros(H)
    n = np.zeros(H)
    hold = np.zeros(H)                      # baseline 1: the last real scan stays as it is
    mean_b = np.zeros(H)                    # baseline 2: the test set's mean scan (no information about this scene)
    mean_scan = np.concatenate([episode_obs_vector(e)[:, :36] for e in episodes]).mean(0)
    for ep in episodes:
        ov = episode_obs_vector(ep)
        T = len(ep["reward"])
        for s in range(0, T - context - 1, stride):
            h = min(H, T - s - context)
            if h < 1:
                continue
            pred, true, rp, rt = dream(agent, ep, s, context, h)
            lid[:h] += np.abs(pred[:, :36] - true[:, :36]).mean(1)
            goal[:h] += np.abs(pred[:, 36] - true[:, 36])
            rew[:h] += np.abs(rp - rt)
            hold[:h] += np.abs(ov[s + context - 1, :36][None] - true[:, :36]).mean(1)
            mean_b[:h] += np.abs(mean_scan[None] - true[:, :36]).mean(1)
            n[:h] += 1
    k = np.maximum(n, 1)
    # floor: reconstruction from the posterior (every real observation seen), same episodes
    rec = []
    with torch.no_grad():
        for ep in episodes:
            o = torch.as_tensor(episode_obs_vector(ep))[None]
            a_ = torch.as_tensor(ep["action"], dtype=torch.float32)[None]
            f_ = torch.as_tensor(ep["is_first"], dtype=torch.float32)[None]
            post, _ = agent.rssm.observe(agent.encoder(o), a_, f_)
            pr = agent.decoder.predict(agent.rssm.feat(post)[0]).numpy()
            rec.append(np.abs(pr[:, :36] - o[0, :, :36].numpy()).mean(1))
    rec = float(np.concatenate(rec).mean())
    return {"posterior_recon_lidar_mae_m": rec,"lidar_mae_m": (lid / k).tolist(), "goal_rho_mae_m": (goal / k).tolist(), "reward_mae": (rew / k).tolist(),
            "baseline_hold_last_lidar_mae_m": (hold / k).tolist(), "baseline_mean_scan_lidar_mae_m": (mean_b / k).tolist(),
            "count": n.astype(int).tolist(), "context": context, "horizon": horizon}


def make_testset(ckpt, n=40, seed=20000):
    from envs.go2_nav_2d import Go2Nav2D, NavConfig
    from scripts.rollout import AgentPolicy, run_episode
    agent = load_agent(ckpt)
    TESTSET.mkdir(parents=True, exist_ok=True)
    env = Go2Nav2D(NavConfig(max_steps=300))
    pol = AgentPolicy(agent, explore=True)
    lens = []
    for i in range(n):
        ep, s = run_episode(env, pol, {"seed": seed + i}, meta={"source": "openloop_testset", "policy": str(ckpt)})
        save_episode(TESTSET / f"ep_{i:03d}.npz", ep)
        lens.append(len(ep["reward"]))
    write_json(TESTSET / "summary.json", {"episodes": n, "steps": int(sum(lens)), "ckpt": str(ckpt),
                                          "world_seeds": [seed, seed + n - 1], "policy": "actor sample (explore)"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--make-testset", action="store_true")
    ap.add_argument("--episodes", nargs="*", help="episode files (default: the fixed 2-D test set)")
    ap.add_argument("--context", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--tag")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_all(a.seed)
    if a.make_testset:
        make_testset(a.ckpt)
        return
    files = a.episodes or sorted(glob.glob(str(TESTSET / "ep_*.npz")))
    eps = [load_episode(f) for f in files]
    agent = load_agent(a.ckpt)
    res = open_loop_errors(agent, eps, a.context, a.horizon, a.stride)
    res.update(ckpt=a.ckpt, episodes=len(eps), files=files[:3] + (["..."] if len(files) > 3 else []))
    tag = a.tag or Path(a.ckpt).parent.name
    write_json(OUT / f"{tag}_h{a.horizon}.json", res)
    print(tag, "posterior reconstruction LiDAR MAE:", round(res["posterior_recon_lidar_mae_m"], 3))
    for key in ("lidar_mae_m", "baseline_hold_last_lidar_mae_m", "baseline_mean_scan_lidar_mae_m"):
        print(tag, key, "at steps 1/10/25/50:", [round(res[key][i], 3) for i in (0, 9, 24, 49) if i < a.horizon])


if __name__ == "__main__":
    main()
