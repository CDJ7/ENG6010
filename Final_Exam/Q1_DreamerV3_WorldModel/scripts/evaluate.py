"""Evaluate goal-reaching policies on the full MuJoCo Go2 in held-out scenes (never seen in training).

    python scripts/evaluate.py --policy random
    python scripts/evaluate.py --policy planner
    python scripts/evaluate.py --policy dreamer --ckpt results/runs/main_s0/final.pt [--safety]
    python scripts/evaluate.py --policy dreamer2d --ckpt ...      # same episodes in the 2-D twin (sim gap)

Episodes: for each held-out building (csi_office, csi_apartment, csi_warehouse) `--per-env` episodes with seeds
0.., each with 2-5 random boxes / cylinders, a random start pose and a goal 2-6 m away (geodesic). Identical for
every policy. --hard: a second set with goals 4-10 m away and 0.55 m start / goal clearance (beyond the 1.5-6 m
training distances). The robot runs through RealGo2Session(SimLink(sim)) at 10 Hz, 60 s limit.

Policies:
  random     uniform actions in [-1, 1]^3 (same action mapping)
  planner    Phase 2 Navigator.go_to (occupancy grid from the LiDAR, cost-field planner, pure pursuit, its own
             safety layer), the dog repo's navigation stack, unchanged
  dreamer    the DreamerV3 actor (mode of the policy), raw: no safety layer
  dreamer --safety   the same with Phase 2's SafetyLayer (real_safety_config: stop at a 0.40 m nose gap) as the
             last word, as in real/deploy.py; interventions are counted
  dreamer2d  the DreamerV3 actor in the 2-D twin on the same worlds / starts / goals (for the 2-D -> MuJoCo gap)

Metrics per episode: success (within 0.35 m of the goal), collision (any MuJoCo contact of the body with
anything but the floor), time to goal, path length, SPL = success x l / max(path, l) with l = geodesic
distance to the goal minus the 0.35 m arrival radius,
safety-layer interventions. Writes results/eval_mujoco/<tag>.json (summary + every episode) and <tag>.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import RESULTS, CsvLog, cap_threads, seed_all, write_json  # noqa: E402

cap_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

from envs.go2_nav_mujoco import (HELDOUT_ENVS, MujocoNavScene, collided, episode_world,  # noqa: E402
                                 run_mujoco_episode)

OUT = RESULTS / "eval_mujoco"


def episode_seed(seed, env_id, i):
    """Torch seed of one evaluation episode. The agent samples its posterior latent z while acting (as DreamerV3
    does), so an episode's outcome depends on the random stream; seeding per episode makes every episode
    reproducible on its own (and lets make_videos.py replay exactly an evaluated episode)."""
    names = list(HELDOUT_ENVS)
    k = names.index(env_id) if env_id in names else 99
    return int(seed) * 1_000_003 + k * 1000 + int(i)


HARD = dict(dist=(4.0, 10.0), min_clear=0.55)


def hard_or_normal(env_id, i, hard=False):
    """The standard held-out episode i, or (hard) the i-th episode of the harder set (seed 1000 + i)."""
    return episode_world(env_id, 1000 + i, **HARD) if hard else episode_world(env_id, i)


def episodes(per_env, envs=HELDOUT_ENVS):
    for env in envs:
        for i in range(per_env):
            yield env, i


class Arrived(Exception):
    pass


def run_planner(scene, max_steps=600, frame_cb=None, arrive_m=0.35):
    """Phase 2 Navigator.go_to on the session; stops on arrival, collision or time limit."""
    from navigation.explorer import Navigator
    from navigation.occupancy import OccupancyGrid
    sess, sim = scene.session, scene.sim
    st = sess.state()
    grid = OccupancyGrid(origin=st.position[:2] - 9.0, size=(18.0, 18.0))
    out = {"collision": False, "steps": 0}
    traj, path = [], [0.0]
    last = [st.position[:2].copy()]

    def on_tick(nav):
        out["steps"] += 1
        s = nav.sim.state()
        p = s.position[:2]
        path[0] += float(np.hypot(*(p - last[0])))
        last[0] = p.copy()
        traj.append(np.array([p[0], p[1], s.yaw]))
        if frame_cb is not None:
            frame_cb(out["steps"] - 1, None, traj[-1], nav.vel.last, nav.vel.last)
        if collided(sim):
            out["collision"] = True
            raise Arrived()
        if np.hypot(*(scene.goal - p)) <= arrive_m:
            raise Arrived()
        if out["steps"] >= max_steps:
            raise Arrived()

    nav = Navigator(sess, grid=grid, verbose=False, on_tick=[on_tick])
    t_end = max_steps * 0.1
    try:
        while out["steps"] < max_steps:
            ok = nav.go_to(scene.goal, timeout=t_end, tol=0.6, final_tol=0.15)
            if not ok:
                nav.hold(0.5)          # replan after a failure (the planner backs off on its own)
    except Arrived:
        pass
    sess.stop()
    pose = traj[-1] if traj else np.array([*st.position[:2], st.yaw])
    d = float(np.hypot(*(scene.goal - pose[:2])))
    res = {"success": (d <= arrive_m) and not out["collision"], "collision": out["collision"],
           "timeout": out["steps"] >= max_steps and d > arrive_m, "steps": out["steps"],
           "time_s": round(out["steps"] * 0.1, 2), "path_m": round(path[0], 3),
           "interventions": int(nav.log.safety_stops), "final_dist": round(d, 3)}
    return res, np.array(traj)


def load_actor(ckpt):
    from dreamer.agent import Agent, AgentConfig
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    agent = Agent(AgentConfig(**ck["cfg"]))
    agent.load_state_dict(ck["state"])
    agent.eval()
    return agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["random", "planner", "dreamer", "dreamer2d"], required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--safety", action="store_true")
    ap.add_argument("--per-env", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0, help="policy sampling seed (episodes are fixed)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--hard", action="store_true",
                    help="harder held-out set: goals 4-10 m away (geodesic; training used 1.5-6 m), start / goal "
                         "clearance 0.55 m instead of 0.75 m (so narrower passages), episode seeds 1000+")
    a = ap.parse_args()
    seed_all(a.seed)
    tag = a.tag or (a.policy + ("_safety" if a.safety else "") +
                    (f"_{Path(a.ckpt).parent.name}" if a.ckpt else "") + ("_hard" if a.hard else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    log = CsvLog(OUT / f"{tag}.csv")
    agent = load_actor(a.ckpt) if a.policy.startswith("dreamer") else None
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for env_id, i in episodes(a.per_env):
        torch.manual_seed(episode_seed(a.seed, env_id, i))
        world, start, yaw, goal, shortest = hard_or_normal(env_id, i, a.hard)
        if a.policy == "dreamer2d":
            from envs.go2_nav_2d import Go2Nav2D, NavConfig
            from scripts.rollout import AgentPolicy, run_episode
            env2 = Go2Nav2D(NavConfig(randomize=False, max_steps=a.max_steps))
            _, s = run_episode(env2, AgentPolicy(agent), {"world": world, "start": (start, yaw, goal)}, record=False)
            res = {"success": s["success"], "collision": s["collision"], "timeout": not (s["success"] or s["collision"]),
                   "steps": s["steps"], "time_s": s["time_s"], "path_m": round(s["path_m"], 3), "interventions": 0}
        else:
            scene = MujocoNavScene(env_id, world.prims, start, yaw, goal)
            try:
                if a.policy == "planner":
                    res, _ = run_planner(scene, a.max_steps)
                else:
                    safety = None
                    if a.safety:
                        from navigation.local import SafetyLayer
                        from real_robot.session import real_safety_config
                        safety = SafetyLayer(real_safety_config())
                    if a.policy == "random":
                        erng = np.random.default_rng(episode_seed(a.seed, env_id, i))
                        act = lambda o, f, erng=erng: erng.uniform(-1, 1, 3)
                    else:
                        from scripts.rollout import AgentPolicy
                        act = AgentPolicy(agent, explore=False)
                    res, _ = run_mujoco_episode(scene, act, a.max_steps, safety=safety)
            finally:
                scene.close()
        ref = max(shortest - 0.35, 0.05)        # shortest path to the 0.35 m arrival circle
        res.update(env=env_id, episode=i, shortest_m=round(ref, 3),
                   spl=round(float(res["success"]) * ref / max(res["path_m"], ref), 4))
        res.pop("start", None)
        rows.append(res)
        log.write(res)
        print(f"[{tag}] {env_id} #{i}: success={res['success']} collision={res['collision']} "
              f"t={res['time_s']}s path={res['path_m']} spl={res['spl']}", flush=True)
    succ = [r for r in rows if r["success"]]
    summary = {"policy": tag, "episodes": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
               "collision_rate": float(np.mean([r["collision"] for r in rows])),
               "collisions_per_episode": float(np.mean([r["collision"] for r in rows])),
               "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
               "spl": float(np.mean([r["spl"] for r in rows])),
               "time_to_goal_s": float(np.mean([r["time_s"] for r in succ])) if succ else None,
               "path_over_shortest": float(np.mean([r["path_m"] / r["shortest_m"] for r in succ])) if succ else None,
               "interventions_per_episode": float(np.mean([r["interventions"] for r in rows])),
               "per_env": {e: float(np.mean([r["success"] for r in rows if r["env"] == e])) for e in HELDOUT_ENVS},
               "wall_s": round(time.time() - t0, 1), "args": vars(a)}
    write_json(OUT / f"{tag}.json", {"summary": summary, "episodes": rows})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
