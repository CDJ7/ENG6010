"""All Q1 charts and the summary of numbers quoted in the README / report, from the result files only.

    python scripts/make_plots.py

Reads results/runs/*/{eval,train,grads,episodes}.csv + done.json, results/eval_mujoco/*.json,
results/openloop/*.json, results/timing.json; writes results/plots/*.png and results/summary.json.
Missing inputs are skipped (the summary says what was found).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import RESULTS, RUNS, write_json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PLOTS = RESULTS / "plots"
COL = {"main": "#2b6cb0", "gauss": "#dd6b20", "cat_noh": "#805ad5", "mse": "#c53030", "twohot_x100": "#2f855a",
       "mse_x100": "#d69e2e", "h5": "#718096", "h15": "#2b6cb0", "h50": "#38a169", "h200": "#e53e3e",
       "random": "#a0aec0", "planner": "#2f855a", "dreamer": "#2b6cb0", "dreamer_safety": "#805ad5"}
LABEL = {"main": "DreamerV3 (cat. z + GRU h)", "gauss": "single Gaussian z, no h", "cat_noh": "cat. z, no h",
         "mse": "MSE (no symlog / two-hot)", "twohot_x100": "two-hot, rewards x100",
         "mse_x100": "MSE, rewards x100"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def read_csv(p):
    if not Path(p).exists():
        return []
    with open(p) as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def runs(name):
    """{seed: run dir} for runs called <name>_s<seed>."""
    out = {}
    for d in sorted(RUNS.glob(f"{name}_s*")):
        try:
            out[int(d.name.rsplit("_s", 1)[1])] = d
        except ValueError:
            pass
    return out


def col(rows, k):
    return np.array([r[k] for r in rows], float)


def at_step(rows, step, key):
    """Value of `key` in the eval row closest to env step `step` (<=)."""
    ok = [r for r in rows if r["env_steps"] <= step + 1]
    return ok[-1][key] if ok else np.nan


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    return f"results/plots/{name}.png"


def smooth(x, k=200):
    if len(x) < 3:
        return x
    k = max(1, min(k, len(x) // 5 or 1))
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0))
    return (c[k:] - c[:-k]) / k


# ======================================================================================== main runs
def main_curves(S):
    R = runs("main")
    if not R:
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    finals = {}
    for s, d in R.items():
        ev = read_csv(d / "eval.csv")
        if not ev:
            continue
        x = col(ev, "env_steps") / 1000
        ax[0].plot(x, col(ev, "eval2d/success"), "-o", ms=3, label=f"seed {s}", color=plt.cm.Blues(0.45 + 0.2 * s))
        ax[1].plot(x, col(ev, "eval2d/collision"), "-o", ms=3, color=plt.cm.Reds(0.45 + 0.2 * s))
        ep = read_csv(d / "episodes.csv")
        if ep:
            ax[2].plot(col(ep, "env_steps")[len(col(ep, "env_steps")) - len(smooth(col(ep, "return"), 50)):] / 1000,
                       smooth(col(ep, "return"), 50), color=plt.cm.Greens(0.45 + 0.2 * s), label=f"seed {s}")
        done = json.loads((d / "done.json").read_text()) if (d / "done.json").exists() else None
        finals[s] = {"env_steps": ev[-1]["env_steps"], "success": ev[-1]["eval2d/success"],
                     "collision": ev[-1]["eval2d/collision"], "spl": ev[-1]["eval2d/spl"],
                     "return": ev[-1]["eval2d/return"], "finished": done is not None,
                     "wall_h": round(done["wall_s"] / 3600, 2) if done else round(ev[-1]["wall_s"] / 3600, 2),
                     "best_success": float(col(ev, "eval2d/success").max())}
    ax[0].set(title="2-D eval success (30 held-out episodes)", xlabel="env steps (k)", ylim=(-0.02, 1.02))
    ax[1].set(title="2-D eval collision rate", xlabel="env steps (k)", ylim=(-0.02, 1.02))
    ax[2].set(title="training episode return (moving avg 50)", xlabel="env steps (k)")
    ax[0].legend()
    S["main"] = {"seeds": finals, "plot": save(fig, "q1_main_learning_curves")}
    if finals:
        v = [f["success"] for f in finals.values()]
        S["main"]["final_success_mean"] = float(np.mean(v))
        S["main"]["final_success_std"] = float(np.std(v))
    # world model losses
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    for s, d in R.items():
        tr = read_csv(d / "train.csv")
        if not tr:
            continue
        x = col(tr, "updates") / 1000
        for a, k, t in zip(ax, ("wm/dec", "wm/reward", "wm/kl_dyn", "actor/entropy"),
                           ("decoder loss (symlog MSE)", "reward loss (two-hot NLL)", "KL dyn (nats, free bits 1)",
                            "actor entropy")):
            a.plot(x, col(tr, k), label=f"seed {s}")
            a.set(title=t, xlabel="updates (k)")
    ax[0].legend()
    S["main"]["wm_plot"] = save(fig, "q1_main_world_model_losses")


# ======================================================================================== ablations
ABL_STEP = 25000


def ablation_table(names, S, key):
    tab = {}
    for n in names:
        src = runs("main") if n == "main" else runs(n)
        vals, cols, spl, walls, ups = [], [], [], [], []
        for s, d in src.items():
            ev = read_csv(d / "eval.csv")
            if not ev or ev[-1]["env_steps"] < ABL_STEP * 0.99:
                continue
            vals.append(at_step(ev, ABL_STEP, "eval2d/success"))
            cols.append(at_step(ev, ABL_STEP, "eval2d/collision"))
            spl.append(at_step(ev, ABL_STEP, "eval2d/spl"))
            tr = read_csv(d / "train.csv")
            if tr:
                ups.append(float(np.mean(col(tr, "time/update_s"))))
        if vals:
            tab[n] = {"seeds": len(vals), "success": float(np.mean(vals)), "success_per_seed": vals,
                      "collision": float(np.mean(cols)), "spl": float(np.mean(spl)),
                      "update_s": float(np.mean(ups)) if ups else None}
    S[key] = {"at_env_steps": ABL_STEP, "table": tab}
    return tab


def latent(S):
    names = ["main", "gauss", "cat_noh"]
    tab = ablation_table(names, S, "latent")
    if len(tab) < 2:
        return
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    for n in names:
        for s, d in (runs("main") if n == "main" else runs(n)).items():
            if s > 1:
                continue
            tr = [r for r in read_csv(d / "train.csv") if r["env_steps"] <= ABL_STEP]
            if not tr:
                continue
            x = col(tr, "env_steps") / 1000
            kw = dict(color=COL[n], alpha=1 if s == 0 else 0.5, label=LABEL[n] if s == 0 else None)
            ax[0].plot(x, col(tr, "wm/dec"), **kw)
            ax[1].plot(x, col(tr, "wm/reward"), **kw)
            ax[2].plot(x, col(tr, "wm/kl_dyn"), **kw)
    ax[0].set(title="reconstruction loss", xlabel="env steps (k)", yscale="log")
    ax[1].set(title="reward loss", xlabel="env steps (k)", yscale="log")
    ax[2].set(title="KL(q || p) (nats)", xlabel="env steps (k)")
    ol = {}
    for n in names:
        f = RESULTS / "openloop" / f"{n}_s0_h50.json"
        if f.exists():
            o = json.loads(f.read_text())
            ol[n] = o
            ax[3].plot(np.arange(1, len(o["lidar_mae_m"]) + 1), o["lidar_mae_m"], color=COL[n], label=LABEL[n])
    ax[3].set(title="open-loop LiDAR error (50 steps)", xlabel="imagined step", ylabel="mean abs error (m)")
    ax[0].legend(fontsize=7)
    S["latent"]["openloop_lidar_mae"] = {n: {"step1": o["lidar_mae_m"][0], "step10": o["lidar_mae_m"][9],
                                             "step50": o["lidar_mae_m"][-1], "mean": float(np.mean(o["lidar_mae_m"]))}
                                         for n, o in ol.items()}
    S["latent"]["plot"] = save(fig, "q1_ablation_latent")
    bar(tab, "q1_ablation_latent_success", "Latent ablation: 2-D eval success at 25k steps", S["latent"])


def bar(tab, name, title, slot):
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ks = list(tab)
    x = np.arange(len(ks))
    ax.bar(x, [tab[k]["success"] for k in ks], color=[COL.get(k, "#888") for k in ks])
    for i, k in enumerate(ks):
        for v in tab[k]["success_per_seed"]:
            ax.plot(i, v, "k.", ms=6)
    ax.set_xticks(x, [LABEL.get(k, k) for k in ks], rotation=15, ha="right", fontsize=8)
    ax.set(ylim=(0, 1), ylabel="success rate", title=title)
    slot["bar_plot"] = save(fig, name)


def symlog_abl(S):
    names = ["main", "mse", "twohot_x100", "mse_x100"]
    tab = ablation_table(names, S, "symlog")
    if len(tab) < 2:
        return
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    gstats = {}
    for n in names:
        src = runs("main") if n == "main" else runs(n)
        if 0 not in src:
            continue
        g = read_csv(src[0] / "grads.csv")
        g = [r for r in g if r["update"] <= ABL_STEP / 2]
        if not g:
            continue
        x = col(g, "update") / 1000
        for a, k in zip(ax[:3], ("grad_wm", "grad_critic", "grad_actor")):
            a.plot(x[len(x) - len(smooth(col(g, k))):], smooth(col(g, k)), color=COL[n], label=LABEL[n])
        ax[3].plot(x[len(x) - len(smooth(col(g, "critic_loss"))):], smooth(col(g, "critic_loss")), color=COL[n])
        gstats[n] = {k: {"median": float(np.median(col(g, k))), "p99": float(np.percentile(col(g, k), 99)),
                         "max": float(col(g, k).max())} for k in ("grad_wm", "grad_critic", "grad_actor")}
    for a, t in zip(ax, ("world-model gradient norm", "critic gradient norm", "actor gradient norm",
                         "critic loss")):
        a.set(title=t, xlabel="updates (k)", yscale="log")
    ax[0].legend(fontsize=7)
    S["symlog"]["grad_norms_seed0"] = gstats
    S["symlog"]["plot"] = save(fig, "q1_ablation_symlog_grads")
    bar(tab, "q1_ablation_symlog_success", "Symlog / two-hot ablation: success at 25k steps", S["symlog"])


def horizon(S):
    names = ["h5", "main", "h50", "h200"]
    tab = ablation_table(["h5", "main", "h50"], S, "horizon")
    hmap = {"h5": 5, "main": 15, "h50": 50, "h200": 200}
    # cost per update from train.csv / timing
    cost = {}
    for n in names:
        src = runs("main") if n == "main" else runs(n)
        if 0 in src:
            tr = read_csv(src[0] / "train.csv")
            if tr:
                cost[n] = {"update_s": float(np.mean(col(tr, "time/update_s"))),
                           "env_steps": int(tr[-1]["env_steps"])}
                ev = read_csv(src[0] / "eval.csv")
                if ev:
                    cost[n]["last_eval_success"] = ev[-1]["eval2d/success"]
                    cost[n]["last_eval_steps"] = int(ev[-1]["env_steps"])
    tim = RESULTS / "timing.json"
    S["horizon"]["cost"] = cost
    if tim.exists():
        S["horizon"]["timing"] = json.loads(tim.read_text())
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.3))
    hs = [n for n in ["h5", "main", "h50"] if n in tab]
    ax[0].plot([hmap[n] for n in hs], [tab[n]["success"] for n in hs], "o-", color="#2b6cb0")
    for n in hs:
        for v in tab[n]["success_per_seed"]:
            ax[0].plot(hmap[n], v, "k.", ms=5)
    if "h200" in cost:
        ax[0].plot(200, cost["h200"].get("last_eval_success", np.nan), "x", color="#e53e3e", ms=8,
                   label=f"H=200 after {cost['h200']['env_steps'] // 1000}k steps only")
        ax[0].legend(fontsize=7)
    ax[0].set(xscale="log", xticks=[5, 15, 50, 200], xticklabels=["5", "15", "50", "200"], ylim=(0, 1),
              title="2-D success at 25k steps vs H", xlabel="imagination horizon H")
    if "timing" in S["horizon"]:
        t = S["horizon"]["timing"]["horizon"]
        H = sorted(int(k) for k in t)
        ax[1].plot(H, [t[str(h)]["update_s"] for h in H], "o-", color="#c53030", label="seconds / update")
        ax2 = ax[1].twinx()
        ax2.plot(H, [t[str(h)]["update_mem_mb"] for h in H], "s--", color="#718096", label="memory per update (MB)")
        ax2.set_ylabel("extra RAM per update (MB)")
        ax[1].set(xscale="log", yscale="log", title="cost per update (CPU)", xlabel="H", ylabel="s / update")
    f = RESULTS / "openloop" / "main_s0_h200.json"
    if f.exists():
        o = json.loads(f.read_text())
        y = np.array(o["lidar_mae_m"])
        n = np.array(o["count"])
        ok = n >= 5
        xs = np.arange(1, len(y) + 1)[ok]
        ax[2].plot(xs, y[ok], color="#2b6cb0", label="world model (prior rollout)")
        for key, lab, col_ in (("baseline_hold_last_lidar_mae_m", "hold the last real scan", "#dd6b20"),
                               ("baseline_mean_scan_lidar_mae_m", "mean scan of the test set", "#718096")):
            if key in o:
                ax[2].plot(xs, np.array(o[key])[ok], "--", color=col_, label=lab)
        if "posterior_recon_lidar_mae_m" in o:
            ax[2].axhline(o["posterior_recon_lidar_mae_m"], color="#2f855a", ls="-.", lw=1,
                          label="reconstruction (all obs. seen)")
        ax[2].legend(fontsize=6, loc="lower right")
        for h in (5, 15, 50):
            ax[2].axvline(h, color="#a0aec0", ls=":")
            ax[2].text(h, ax[2].get_ylim()[1] if False else y[ok].max(), f"H={h}", fontsize=7, rotation=90,
                       va="top")
        ax[2].set(title="compounding model error (main_s0)", xlabel="imagined steps from the last real obs.",
                  ylabel="LiDAR mean abs error (m)")
        S["horizon"]["openloop"] = {f"step{k}": float(y[k - 1]) for k in (1, 5, 15, 50, 100, 200)
                                    if k <= len(y) and n[k - 1] >= 5}
        for key in ("baseline_hold_last_lidar_mae_m", "baseline_mean_scan_lidar_mae_m"):
            if key in o:
                S["horizon"][key.replace("_lidar_mae_m", "")] = {f"step{k}": float(o[key][k - 1]) for k in (1, 5, 15, 50, 100, 200)
                                                                 if k <= len(y) and n[k - 1] >= 5}
        if "posterior_recon_lidar_mae_m" in o:
            S["horizon"]["posterior_recon_lidar_mae_m"] = o["posterior_recon_lidar_mae_m"]
        S["horizon"]["openloop_counts"] = {f"step{k}": int(n[k - 1]) for k in (1, 50, 100, 200) if k <= len(y)}
    S["horizon"]["plot"] = save(fig, "q1_ablation_horizon")


# ======================================================================================== MuJoCo eval
def mujoco(S):
    """Standard held-out set -> S["mujoco"]; the harder set (evaluate.py --hard, files *_hard.json) -> S["mujoco_hard"]."""
    D = RESULTS / "eval_mujoco"
    if not D.exists():
        return
    for suffix, slot, title in (("", "mujoco", "held-out MuJoCo, goals 2-6 m"),
                                ("_hard", "mujoco_hard", "held-out MuJoCo, goals 4-10 m")):
        order = [k + suffix for k in ("random", "planner", "dreamer_main_s0", "dreamer_main_s1", "dreamer_main_s2",
                                      "dreamer_safety_main_s0", "dreamer2d_main_s0")]
        tab = {}
        for f in sorted(D.glob("*.json")):
            if f.stem.endswith("_hard") != bool(suffix):
                continue
            z = json.loads(f.read_text())["summary"]
            tab[f.stem] = {k: z[k] for k in ("episodes", "success_rate", "collision_rate", "spl", "time_to_goal_s",
                                             "path_over_shortest", "interventions_per_episode", "per_env",
                                             "timeout_rate")}
            ep = json.loads(f.read_text())["episodes"]
            sh = [e["shortest_m"] for e in ep]
            tab[f.stem]["shortest_m_median"] = float(np.median(sh))
            tab[f.stem]["shortest_m_range"] = [float(min(sh)), float(max(sh))]
        if not tab:
            continue
        S[slot] = {"table": tab}
        ks = [k for k in order if k in tab] + [k for k in tab if k not in order]
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
        x = np.arange(len(ks))
        nice = {"random": "random", "planner": "Phase 2 planner\n+ safety", "dreamer2d_main_s0": "DreamerV3 s0\nin the 2-D twin",
                "dreamer_safety_main_s0": "DreamerV3 s0\n+ safety layer"}
        lab = [nice.get(k[:len(k) - len(suffix)] if suffix else k,
                        (k[:len(k) - len(suffix)] if suffix else k).replace("dreamer_main_", "DreamerV3 ")) for k in ks]
        cl = ["#a0aec0" if "random" in k else "#2f855a" if "planner" in k else "#805ad5" if "safety" in k else
              "#d69e2e" if "2d" in k else "#2b6cb0" for k in ks]
        for a, k, t in zip(ax, ("success_rate", "collision_rate", "spl"), ("success rate", "collision rate", "SPL")):
            a.bar(x, [tab[q][k] for q in ks], color=cl)
            a.set_xticks(x, lab, fontsize=7, rotation=35, ha="right")
            a.set(ylim=(0, 1), title=f"{t} ({title})")
            a.title.set_fontsize(9)
        S[slot]["plot"] = save(fig, f"q1_mujoco_eval{suffix}")
        ms = [k + suffix for k in ("dreamer_main_s0", "dreamer_main_s1", "dreamer_main_s2") if k + suffix in tab]
        if ms:
            S[slot]["dreamer_mean_success"] = float(np.mean([tab[k]["success_rate"] for k in ms]))
            S[slot]["dreamer_seeds"] = len(ms)
        if "dreamer2d_main_s0" + suffix in tab and "dreamer_main_s0" + suffix in tab:
            S[slot]["sim_gap_success"] = {"twin_2d": tab["dreamer2d_main_s0" + suffix]["success_rate"],
                                          "mujoco": tab["dreamer_main_s0" + suffix]["success_rate"]}


def real_openloop(S):
    f = RESULTS / "openloop"
    out = {}
    for tag in ("real", "real_finetuned", "sim_main_s0"):
        p = f / f"{tag}_h50.json"
        if p.exists():
            o = json.loads(p.read_text())
            out[tag] = {"step1": o["lidar_mae_m"][0], "step10": o["lidar_mae_m"][min(9, len(o["lidar_mae_m"]) - 1)],
                        "mean": float(np.mean(o["lidar_mae_m"]))}
    if out:
        S["real_openloop"] = out


def main():
    S = {"found_runs": sorted(d.name for d in RUNS.glob("*_s*") if d.is_dir())}
    for fn in (main_curves, latent, symlog_abl, horizon, mujoco, real_openloop):
        try:
            fn(S)
        except Exception as e:                     # keep going: one missing piece must not stop the others
            S.setdefault("errors", {})[fn.__name__] = repr(e)
    write_json(RESULTS / "summary.json", S)
    print(json.dumps({k: (v if k in ("found_runs", "errors") else "ok") for k, v in S.items()}, indent=1))


if __name__ == "__main__":
    main()
