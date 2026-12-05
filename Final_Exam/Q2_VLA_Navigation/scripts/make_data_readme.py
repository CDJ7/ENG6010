"""Generate training_data/README.md, stats.json and plots/ for Q2 from the episode files (numbers only from files).

    python scripts/make_data_readme.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from envs.objects import COLORS, RADIUS, TEST_TEMPLATES, TRAIN_TEMPLATES, TURN_TEMPLATES  # noqa: E402

DATA = Q2 / "training_data"
PLOTS = DATA / "plots"
SPLIT_ORDER = ["train", "val", "test_place", "test_phrase", "test_scene"]
plt.rcParams.update({"figure.dpi": 120, "font.size": 8.5, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def template_of(ins):
    for t in TRAIN_TEMPLATES + TURN_TEMPLATES + TEST_TEMPLATES:
        pre = t.split("{")[0]
        post = t.split("}")[-1]
        if ins.startswith(pre) and ins.endswith(post) and (pre or post):
            return t
    return "other"


def load_split(folder):
    eps = []
    for d in sorted(Path(folder).glob("ep_*")):
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        z = np.load(d / "data.npz")
        eps.append((d, m, {k: z[k] for k in z.files}))
    return eps


def dir_mb(d):
    return sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file()) / 1e6


def split_stats(eps, folder):
    if not eps:
        return {"episodes": 0, "frames": 0}
    T = np.array([len(z["action"]) for _, _, z in eps])
    ok = [m["expert"].get("success", False) for _, m, _ in eps]
    wrong = [m["expert"].get("wrong_object", False) for _, m, _ in eps]
    coll = [m["expert"].get("collision", False) for _, m, _ in eps]
    path = [float(np.sum(np.hypot(*np.diff(z["pose"][:, :2], axis=0).T))) for _, _, z in eps]
    acts = np.concatenate([z["action"] for _, _, z in eps])
    s = {"episodes": len(eps), "frames": int(T.sum()), "minutes": round(T.sum() / 600, 1),
         "length_mean": round(float(T.mean()), 1), "length_min": int(T.min()), "length_max": int(T.max()),
         "expert_success": int(sum(ok)), "expert_success_rate": round(float(np.mean(ok)), 3),
         "expert_wrong_object": int(sum(wrong)), "expert_collisions": int(sum(coll)),
         "path_m_mean": round(float(np.mean(path)), 2),
         "scenes": dict(Counter(m.get("scene", "real") for _, m, _ in eps)),
         "targets": dict(Counter(_target(m) for _, m, _ in eps).most_common()),
         "templates": dict(Counter(template_of(m["instruction"]) for _, m, _ in eps).most_common()),
         "unique_instructions": len({m["instruction"] for _, m, _ in eps}),
         "objects_per_scene_mean": round(float(np.mean([len(m.get("objects", [])) for _, m, _ in eps])), 2),
         "target_behind_start": int(sum(m.get("behind", False) for _, m, _ in eps)),
         "action_mean": np.round(acts.mean(0), 4).tolist(), "action_std": np.round(acts.std(0), 4).tolist(),
         "size_mb": round(dir_mb(folder), 1)}
    if any("wall_s" in m for _, m, _ in eps):
        s["collect_wall_s_mean"] = round(float(np.mean([m.get("wall_s", np.nan) for _, m, _ in eps])), 1)
    return s


def _target(m):
    if "objects" in m:
        o = m["objects"][m["target"]]
        return f"{o['color']} {o['kind']}"
    return m.get("target_name", "?")


def plot_actions(sets):
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.4))
    names = ["vx (m/s)", "vy (m/s)", "wz (rad/s)"]
    for name, eps in sets.items():
        if not eps:
            continue
        a = np.concatenate([z["action"] for _, _, z in eps])
        for i in range(3):
            ax[i].hist(a[:, i], bins=40, alpha=0.6, density=True, label=name)
    for i in range(3):
        ax[i].set_title(f"command {names[i]}")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "actions.png")
    plt.close(fig)


def plot_lengths_targets(train):
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.6))
    T = [len(z["action"]) / 10 for _, _, z in train]
    ax[0].hist(T, bins=25, color="#2b6cb0")
    ax[0].set_title("episode length (s), train split")
    c = Counter(_target(m) for _, m, _ in train)
    names = sorted(c, key=lambda k: -c[k])
    cols = [COLORS.get(n.split()[0], (0.5, 0.5, 0.5)) for n in names]
    ax[1].bar(range(len(names)), [c[n] for n in names], color=cols, edgecolor="k", linewidth=0.4)
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax[1].set_title("target object, train split")
    fig.tight_layout()
    fig.savefig(PLOTS / "lengths_targets.png")
    plt.close(fig)


def plot_frames(eps, n=4):
    import imageio.v2 as imageio
    pick = eps[:: max(1, len(eps) // n)][:n]
    fig, ax = plt.subplots(len(pick), 3, figsize=(8, 2.1 * len(pick)))
    ax = np.atleast_2d(ax)
    for r, (d, m, z) in enumerate(pick):
        fr = imageio.mimread(d / "frames.mp4", memtest=False)
        for c, k in enumerate([0, len(fr) // 2, len(fr) - 1]):
            ax[r, c].imshow(fr[k])
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            ax[r, c].grid(False)
            ax[r, c].set_title(f"t = {k / 10:.1f} s", fontsize=7)
        ax[r, 0].set_ylabel(f"'{m['instruction']}'", fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
    fig.tight_layout()
    fig.savefig(PLOTS / "example_frames.png")
    plt.close(fig)


def plot_trajectories(eps, n=6):
    sys.path.insert(0, str(Q2.parent))
    from common.paths import import_q1_envs, setup
    setup()
    import_q1_envs()
    from q1envs.go2_nav_mujoco import load_or_build_map
    from q1envs.world import RES
    pick = eps[:: max(1, len(eps) // n)][:n]
    cols = 3
    rows = int(np.ceil(len(pick) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(9, 3.0 * rows))
    ax = np.atleast_1d(ax).ravel()
    for a, (d, m, z) in zip(ax, pick):
        blocked, origin = load_or_build_map(m["scene"])
        ext = [origin[0], origin[0] + blocked.shape[1] * RES, origin[1], origin[1] + blocked.shape[0] * RES]
        a.imshow(blocked, origin="lower", extent=ext, cmap="Greys", alpha=0.6)
        for i, o in enumerate(m["objects"]):
            a.add_patch(plt.Circle((o["x"], o["y"]), RADIUS[o["kind"]] * o["size"], color=COLORS[o["color"]],
                                   ec="k" if i == m["target"] else "none", lw=1.5))
        p = z["pose"]
        a.plot(p[:, 0], p[:, 1], "-", color="#2b6cb0", lw=1.2)
        a.plot(p[0, 0], p[0, 1], "o", color="#2b6cb0", ms=4)
        xs = np.r_[p[:, 0], [o["x"] for o in m["objects"]]]
        ys = np.r_[p[:, 1], [o["y"] for o in m["objects"]]]
        a.set_xlim(xs.min() - 1.0, xs.max() + 1.0)
        a.set_ylim(ys.min() - 1.0, ys.max() + 1.0)
        a.set_aspect("equal")
        a.set_title(f"{m['scene']}\n'{m['instruction']}'", fontsize=7)
    for a in ax[len(pick):]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(PLOTS / "trajectories.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="unused (deterministic)")
    ap.parse_args()
    PLOTS.mkdir(parents=True, exist_ok=True)
    sim = {s: load_split(DATA / "raw_sim" / s) for s in SPLIT_ORDER}
    real = {p.name: load_split(p) for p in sorted((DATA / "raw_real").glob("*")) if p.is_dir()}
    stats = {"raw_sim": {s: split_stats(e, DATA / "raw_sim" / s) for s, e in sim.items()},
             "raw_real": {s: split_stats(e, DATA / "raw_real" / s) for s, e in real.items()}}
    lr = {}
    for f in sorted((DATA / "lerobot").glob("*.summary.json")):
        j = json.loads(f.read_text())
        lr[j["name"]] = {"episodes": j["episodes"], "frames": j["frames"], "sources": j["sources"],
                         "lerobot_version": j["lerobot_version"]}
    stats["lerobot"] = lr
    (DATA / "stats.json").write_text(json.dumps(stats, indent=1))
    plot_actions({"train (sim expert)": sim["train"], **{f"{k} (real)": v for k, v in real.items()}})
    if sim["train"]:
        plot_lengths_targets(sim["train"])
        plot_frames(sim["train"])
        plot_trajectories(sim["train"])

    rows = []
    for s, st in stats["raw_sim"].items():
        if st["episodes"]:
            rows.append(f"| sim | `{s}` | {st['episodes']} | {st['frames']} | {st['minutes']} | "
                        f"{st['expert_success']} ({st['expert_success_rate']:.0%}) | {st['expert_collisions']} | "
                        f"{', '.join(f'{k} {v}' for k, v in st['scenes'].items())} | {st['unique_instructions']} | {st['size_mb']} MB |")
        else:
            rows.append(f"| sim | `{s}` | 0 | 0 | 0 | - | - | - | - | - |")
    for s, st in stats["raw_real"].items():
        rows.append(f"| real | `{s}` | {st['episodes']} | {st['frames']} | {st.get('minutes', 0)} | "
                    f"{st.get('expert_success', '-')} | - | Room 101 | {st.get('unique_instructions', '-')} | {st.get('size_mb', 0)} MB |")
    if not real:
        rows.append("| real | `real_train`, `real_test` | 0 | 0 | 0 | - | - | Room 101 | - | waiting for the lab session |")
    lr_rows = "\n".join(f"| `{k}` | {v['episodes']} | {v['frames']} | {', '.join(v['sources'])} | {v['lerobot_version']} |"
                        for k, v in lr.items()) or "| (none converted yet) | | | | |"
    tr = stats["raw_sim"]["train"]
    tmpl = "\n".join(f"| `{k}` | {v} |" for k, v in tr.get("templates", {}).items())
    md = f"""# Q2 training data

Generated by `python scripts/make_data_readme.py` from the episode files (all numbers in `stats.json`).

## 1. What is here

| Source | Split | Episodes | Frames (10 Hz) | Minutes | Expert successes | Expert collisions | Scenes | Distinct instructions | Size |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

* **Sim demos** (`raw_sim/<split>/ep_XXXX/`): `python scripts/collect_sim_demos.py --split <split> --episodes N`. The
  expert is Phase 2's navigation stack (`navigation.explorer.Navigator`: occupancy grid seeded with the building
  map, cost-field planner, pure pursuit, safety layer) given the target's true position; it walks to a point
  0.55 m from the target's edge, turns to face it, creeps up to 0.60 m, and holds still for 0.8 s
  (`envs/vla_scene.py: run_expert`). Episodes are deterministic in (split, index).
* **Splits** (seeds never overlap; `scripts/collect_sim_demos.py: SPLITS`):
  `train` and `val` (training scenes `csi_simple_room`, `csi_apartment`, `scenesmith_house_185`),
  `test_place` (training scenes, new object placements), `test_phrase` (training scenes, new placements, **held-out
  phrasings**), `test_scene` (**held-out buildings** `csi_office`, `scenesmith_house_186`).
  Only `train` is used for training; `val` for checkpoint choice; the test splits only for evaluation.
* **Kept for training:** expert episodes that succeeded without a collision (`scripts/to_lerobot.py`); failed
  demonstrations are listed above but not trained on.
* **Real demos** (`raw_real/<split>/`): `real/record_demos.py` (sensors only, the operator drives with the remote;
  see `real/LAB_CHECKLIST.md`). Same format; the action is the dog's measured body velocity.
* **LeRobot datasets** (`lerobot/<name>/`, LeRobotDataset v3.0 written by `scripts/to_lerobot.py`):

| Dataset | Episodes | Frames | Sources | LeRobot |
|---|---|---|---|---|
{lr_rows}

## 2. Schema

Raw episode (`raw_sim/<split>/ep_XXXX/`, `raw_real/<split>/ep_<session>_NN/`):

| File / key | Shape | Units | Meaning |
|---|---|---|---|
| `frames.mp4` | T × 240 × 320 × 3 | RGB, H.264, 10 Hz | Go2 front camera (sim: MuJoCo render of the head camera; real: front camera centre-cropped to 4:3) |
| `data.npz: state` | (T, 6) | m/s, m/s, rad/s | [vx, vy, wz] body velocity (finite difference of the odometry pose, lightly smoothed) + the previous command |
| `data.npz: action` | (T, 3) | m/s, m/s, rad/s | the command sent after observing frame t (sim: the expert's command; real: SportModeState body velocity) |
| `data.npz: pose` | (T, 3) | m, m, rad | [x, y, yaw] (plots and metrics only, not a policy input) |
| `data.npz: t` | (T,) | s | time since the start |
| `meta.json` | | | scene, objects (type, colour, x, y, yaw, size), target index, start pose, instruction, split, expert outcome |

LeRobot features: `observation.images.front` (video 240 × 320 × 3), `observation.state` (6), `action` (3), `task`
(the instruction). For SmolVLA the front camera is renamed to `observation.images.camera1`.

## 3. Instructions (train split)

| Template | Episodes |
|---|---|
{tmpl}

Held-out phrasings (only in `test_phrase`): {", ".join(f"`{t}`" for t in TEST_TEMPLATES)}.
Every scene has 3–5 objects; distractors often share the target's colour or type (e.g. a red box with a blue box
and a red chair), so the instruction has to be read to pick the right one.

## 4. Plots

![actions](plots/actions.png)
![lengths and targets](plots/lengths_targets.png)

Example episodes (first, middle and last frame):

![frames](plots/example_frames.png)

Top-down paths of the expert (target outlined in black):

![trajectories](plots/trajectories.png)

## 5. Statistics

```json
{json.dumps(stats, indent=1)[:6000]}
```
"""
    (DATA / "README.md").write_text(md)
    print(json.dumps({s: v.get("episodes") for s, v in stats["raw_sim"].items()}))


if __name__ == "__main__":
    main()
