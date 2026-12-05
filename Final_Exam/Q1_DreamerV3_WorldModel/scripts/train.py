"""Train DreamerV3 on the 2-D Go2 twin (goal reaching with obstacle avoidance).

    python scripts/train.py --name main --seed 0 --steps 60000
    python scripts/train.py --name gauss --seed 0 --latent gauss --no-deter --steps 30000     # an ablation

Loop (as in DreamerV3): load the 5,000-step random prefill (training_data/sim_prefill), then collect with the
current actor (sampled actions) and do one gradient update every `--train-every` env steps on a batch of
`--batch` sequences of 64 steps. Every `--eval-every` env steps the deterministic policy is scored on 30 fixed
2-D evaluation episodes (world seeds 10000-10029, never used in training).

Writes results/runs/<name>_s<seed>/:
    config.json          all arguments, agent and env configs (reproduction)
    eval.csv             env step, updates, wall time, 2-D eval success / collisions / SPL / return
    train.csv            averages over each logging window (losses, KL, returns, entropy, timing)
    grads.csv            per-update gradient norms (world model, actor, critic) and losses (Q1.2 ablation)
    episodes.csv         every training episode: return, success, collision, length
    final.pt             agent weights (no optimiser), small enough for git
    ckpt_full/latest.pt  weights + optimisers for --resume (gitignored); episodes/ (gitignored) replay episodes;
                         snap_<steps>.pt weights at every evaluation (training-progress videos)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import DATA, RUNS, CsvLog, EpisodeRecorder, cap_threads, seed_all, write_json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from dreamer.agent import Agent, AgentConfig  # noqa: E402
from dreamer.replay import Replay, load_episode, obs_vector, save_episode  # noqa: E402
from envs.go2_nav_2d import Go2Nav2D, NavConfig  # noqa: E402
from scripts.rollout import eval_2d  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60000, help="env steps after the prefill")
    ap.add_argument("--train-every", type=int, default=2, help="one update every N env steps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--log-every", type=int, default=250, help="updates per train.csv row")
    ap.add_argument("--ckpt-every", type=int, default=5000, help="env steps between resumable checkpoints")
    ap.add_argument("--prefill", default=str(DATA / "sim_prefill"))
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-hours", type=float, default=0, help="stop cleanly (resumable) after this wall time")
    # agent options
    ap.add_argument("--latent", choices=["cat", "gauss"], default="cat")
    ap.add_argument("--no-deter", action="store_true", help="drop the deterministic GRU state h_t")
    ap.add_argument("--head-mode", choices=["twohot", "mse"], default="twohot")
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--units", type=int, default=128)
    ap.add_argument("--deter", type=int, default=256)
    ap.add_argument("--imag-starts", type=int, default=256)
    ap.add_argument("--actor-grad", choices=["reinforce", "backprop"], default="reinforce")
    ap.add_argument("--actor-lr", type=float, default=3e-5)
    ap.add_argument("--critic-lr", type=float, default=3e-5)
    ap.add_argument("--vy-off", action="store_true", help="fix vy = 0")
    return ap.parse_args()


def main():
    a = parse()
    cap_threads(a.threads) if a.threads else cap_threads()
    seed_all(a.seed)
    run = RUNS / f"{a.name}_s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "ckpt_full").mkdir(exist_ok=True)
    epdir = run / "ckpt_full" / "episodes"
    epdir.mkdir(exist_ok=True)
    acfg = AgentConfig(latent=a.latent, use_deter=not a.no_deter, head_mode=a.head_mode, reward_scale=a.reward_scale,
                       horizon=a.horizon, units=a.units, deter=a.deter, imag_starts=a.imag_starts,
                       actor_grad=a.actor_grad, actor_lr=a.actor_lr, critic_lr=a.critic_lr)
    ncfg = NavConfig(vy_enabled=not a.vy_off)
    latest = run / "ckpt_full" / "latest.pt"
    resume = a.resume and latest.exists()
    if resume:
        agent, ck = Agent.load(latest, with_opt=True)
        state = ck["loop"]
    else:
        agent = Agent(acfg)
        state = {"env_steps": 0, "episodes": 0, "wall": 0.0, "next_eval": 0, "next_ckpt": a.ckpt_every}
        write_json(run / "config.json", {"args": vars(a), "agent": acfg.to_dict(), "env": ncfg.to_dict(),
                                         "torch": torch.__version__, "threads": torch.get_num_threads()})
    # ---- replay: prefill + this run's own episodes so far
    replay = Replay(capacity=1_000_000, seq_len=a.seq, seed=a.seed)
    for f in sorted(Path(a.prefill).glob("ep_*.npz")):
        replay.add_episode(load_episode(f))
    n_prefill = len(replay)
    if resume:
        for f in sorted(epdir.glob("ep_*.npz")):
            replay.add_episode(load_episode(f))
    print(f"[{run.name}] prefill {n_prefill} steps, replay {len(replay)}, resume={resume}", flush=True)

    ev_log = CsvLog(run / "eval.csv", append=resume)
    tr_log = CsvLog(run / "train.csv", append=resume)
    gr_log = CsvLog(run / "grads.csv", append=resume)
    ep_log = CsvLog(run / "episodes.csv", append=resume)
    env = Go2Nav2D(ncfg, seed=a.seed * 1_000_003 + state["episodes"])
    t_start = time.time() - state["wall"]
    acc, n_acc = {}, 0

    def do_eval():
        e = eval_2d(agent, a.eval_episodes, cfg=NavConfig(vy_enabled=not a.vy_off))
        row = {"env_steps": state["env_steps"], "updates": agent.updates, "wall_s": round(time.time() - t_start, 1),
               **{k: round(v, 4) for k, v in e.items()}}
        ev_log.write(row)
        torch.save({"cfg": agent.cfg.to_dict(), "state": agent.state_dict(), "updates": agent.updates,
                    "env_steps": state["env_steps"]}, run / "ckpt_full" / f"snap_{state['env_steps']:06d}.pt")
        print(f"[{run.name}] eval {row}", flush=True)

    def save_ckpt():
        state["wall"] = time.time() - t_start
        agent.save(latest, {"loop": dict(state)})

    obs, info = env.reset()
    rec = EpisodeRecorder(env.world, {"source": "sim_replay", "run": run.name})
    a_prev = np.zeros(3, np.float32)
    first, r, ret = True, 0.0, 0.0
    pstate = None
    stop = False
    while state["env_steps"] < a.steps and not stop:
        if state["env_steps"] >= state["next_eval"]:
            do_eval()
            state["next_eval"] += a.eval_every
        rec.add(obs, a_prev, 0.0 if first else r, first, False, False, (*env.xy, env.yaw))
        replay.add_step(obs_vector(**obs), a_prev, 0.0 if first else r, first, False)
        act, pstate = agent.policy(pstate, a_prev[None], obs_vector(**obs)[None], np.array([float(first)]), True)
        act = act[0].astype(np.float32)
        obs, r, term, trunc, info = env.step(act)
        ret += r
        first, a_prev = False, act
        state["env_steps"] += 1
        if term or trunc:
            rec.add(obs, act, r, False, True, term, (*env.xy, env.yaw))
            replay.add_step(obs_vector(**obs), act, r, False, term)
            save_episode(epdir / f"ep_{state['episodes']:05d}.npz", rec.finish())
            ep_log.write({"episode": state["episodes"], "env_steps": state["env_steps"], "return": round(ret, 4),
                          "success": int(info["arrived"]), "collision": int(info["collided"]), "length": info["t"],
                          "world": info["world"]})
            state["episodes"] += 1
            obs, info = env.reset()
            rec = EpisodeRecorder(env.world, {"source": "sim_replay", "run": run.name})
            a_prev = np.zeros(3, np.float32)
            first, r, ret, pstate = True, 0.0, 0.0, None
        if state["env_steps"] % a.train_every == 0:
            m = agent.train_step(replay.sample(a.batch))
            gr_log.write({"update": agent.updates, "grad_wm": round(m["grad/wm"], 5),
                          "grad_actor": round(m["grad/actor"], 5), "grad_critic": round(m["grad/critic"], 5),
                          "wm_loss": round(m["wm/loss"], 5), "reward_loss": round(m["wm/reward"], 5),
                          "critic_loss": round(m["critic/loss"], 5), "actor_loss": round(m["actor/loss"], 6)})
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
            n_acc += 1
            if n_acc >= a.log_every:
                tr_log.write({"env_steps": state["env_steps"], "updates": agent.updates,
                              "wall_s": round(time.time() - t_start, 1),
                              **{k: round(v / n_acc, 5) for k, v in acc.items()}})
                acc, n_acc = {}, 0
        if state["env_steps"] >= state["next_ckpt"]:
            save_ckpt()
            state["next_ckpt"] += a.ckpt_every
            if a.max_hours and time.time() - t_start > a.max_hours * 3600:
                print(f"[{run.name}] max-hours reached at {state['env_steps']} steps; resume with --resume")
                stop = True
    if not stop:
        do_eval()
        save_ckpt()
        torch.save({"cfg": agent.cfg.to_dict(), "state": agent.state_dict(), "updates": agent.updates,
                    "env_steps": state["env_steps"]}, run / "final.pt")
        write_json(run / "done.json", {"env_steps": state["env_steps"], "updates": agent.updates,
                                       "episodes": state["episodes"], "wall_s": round(time.time() - t_start, 1),
                                       "replay_steps": len(replay)})
        print(f"[{run.name}] done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
