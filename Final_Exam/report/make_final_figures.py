"""Extra figures for the detailed Final Exam report (report/build_report.py).

    ~/venv/bin/python report/make_final_figures.py

Every plotted number is read from a result file of the question folders (named next to each figure below);
the two pipeline diagrams contain no results. Writes report/figures/final_*.png.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FE = Path(__file__).resolve().parents[1]
Q1, Q2 = FE / "Q1_DreamerV3_WorldModel", FE / "Q2_VLA_Navigation"
OUT = FE / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
Q1_COUNTED = ["G1_try1", "G1_try2", "G1_try3", "G1_try5", "G2_try5", "G2_try6", "G2_try7", "G2_try8",
              "G3_try1", "G3_try2", "G3_try3", "G3_try4", "G3_try5", "G4_try6", "G4_try7", "G4_try8"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------------------------------------------------ pipeline diagrams
def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=color, ec="#333333",
                                lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, wrap=True)


def arrow(ax, p, q, text=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333333"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.06, text, ha="center", fontsize=6.5, color="#444444")


def diagram_q1():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set(xlim=(0, 10), ylim=(0, 4.6))
    ax.axis("off")
    ax.text(0.1, 4.4, "Training (2-D Go2 twin, domain randomised)", fontsize=8, weight="bold")
    box(ax, 0.1, 3.1, 1.9, 1.0, "2-D twin env\n36-ray LiDAR, goal,\nvelocity, prev. action", "#e8f0fb")
    box(ax, 2.6, 3.1, 1.6, 1.0, "Replay buffer\n(prefill 5k random\n+ agent steps)", "#f2f2f2")
    box(ax, 4.8, 3.1, 2.2, 1.0, "World model (RSSM)\nGRU h + 32x32 categorical z\ndecoder, reward, continue", "#fdf0dc")
    box(ax, 7.6, 3.1, 2.3, 1.0, "Actor-critic in imagination\nH = 15 latent steps\nλ-returns, return norm.", "#e3f4e8")
    arrow(ax, (2.0, 3.6), (2.6, 3.6), "x, a, r")
    arrow(ax, (4.2, 3.6), (4.8, 3.6), "16 x 64")
    arrow(ax, (7.0, 3.6), (7.6, 3.6), "latent s")
    ax.plot([8.75, 8.75, 1.05], [3.1, 2.6, 2.6], color="#2b6cb0", lw=0.9)
    ax.add_patch(FancyArrowPatch((1.05, 2.6), (1.05, 3.1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#2b6cb0"))
    ax.text(4.9, 2.3, "the actor drives the env; one world-model + actor-critic update every 2 env steps",
            ha="center", fontsize=6.5, color="#2b6cb0")
    ax.text(0.1, 1.75, "Deployment (MuJoCo Go2 in held-out buildings, and the real Go2 over Wi-Fi)", fontsize=8,
            weight="bold")
    box(ax, 0.1, 0.3, 1.9, 1.1, "Go2 sensors\nLiDAR map -> 36 sectors\nodometry -> goal ρ, θ", "#e8f0fb")
    box(ax, 2.6, 0.3, 1.9, 1.1, "Encoder + RSSM\n(posterior filter,\nevery 0.1 s)", "#fdf0dc")
    box(ax, 5.1, 0.3, 1.8, 1.1, "Actor\n(mirror-averaged\non the real dog)", "#e3f4e8")
    box(ax, 7.5, 0.3, 2.4, 1.1, "Phase 2 safety layer\nstop at 0.40 m nose gap\n-> Move(vx, vy, wz)", "#fbe3e3")
    arrow(ax, (2.0, 0.85), (2.6, 0.85), "x(t)")
    arrow(ax, (4.5, 0.85), (5.1, 0.85), "h, z")
    arrow(ax, (6.9, 0.85), (7.5, 0.85), "a(t)")
    save(fig, "final_q1_pipeline.png")


def diagram_q2():
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set(xlim=(0, 10), ylim=(0, 4.2))
    ax.axis("off")
    ax.text(0.1, 4.0, "Data and fine-tuning", fontsize=8, weight="bold")
    box(ax, 0.1, 2.75, 2.1, 1.0, "Simulator expert demos\n(Phase 2 planner knows\nthe target; MuJoCo Go2)", "#e8f0fb")
    box(ax, 0.1, 1.55, 2.1, 0.9, "Real demos (keyboard\nteleop, lab layout L2)", "#e8f0fb")
    box(ax, 2.8, 2.0, 1.9, 1.3, "LeRobotDataset v3\nimage, state (6),\naction (3), task text", "#f2f2f2")
    box(ax, 5.3, 2.0, 2.2, 1.3, "SmolVLA fine-tune\n(450 M params; action\nexpert 100 M trained)", "#fdf0dc")
    arrow(ax, (2.2, 3.25), (2.8, 2.9))
    arrow(ax, (2.2, 2.0), (2.8, 2.4))
    arrow(ax, (4.7, 2.65), (5.3, 2.65))
    ax.text(0.1, 1.15, "Closed loop at 10 Hz (simulator and real Go2)", fontsize=8, weight="bold")
    box(ax, 0.1, 0.05, 1.8, 0.9, "\"go to the blue bin\"\n+ front camera\n+ velocity, prev. cmd", "#e8f0fb")
    box(ax, 2.4, 0.05, 1.8, 0.9, "SmolVLA: chunk of 50\ncommands, execute 10,\nre-plan every 1 s", "#fdf0dc")
    box(ax, 4.7, 0.05, 2.1, 0.9, "Real dog only: YOLO-World\nfinds the named object,\nbearing steers, LiDAR stops", "#e3f4e8")
    box(ax, 7.3, 0.05, 2.6, 0.9, "Phase 2 safety layer\n(0.40 m nose gap) ->\nGo2 velocity controller", "#fbe3e3")
    arrow(ax, (1.9, 0.5), (2.4, 0.5))
    arrow(ax, (4.2, 0.5), (4.7, 0.5))
    arrow(ax, (6.8, 0.5), (7.3, 0.5))
    ax.add_patch(FancyArrowPatch((6.4, 2.0), (3.3, 0.95), arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color="#2b6cb0", ls="--"))
    ax.text(5.6, 1.4, "fine-tuned weights", fontsize=6.5, color="#2b6cb0")
    save(fig, "final_q2_pipeline.png")


# ------------------------------------------------------------------------------------------ Q1 real runs
def q1_real_tape():
    rows = {r["run"]: r for r in csv.DictReader(open(Q1 / "real" / "lab_sheet_s1.csv"))}
    runs = [r for r in Q1_COUNTED if r in rows]
    tape = [float(rows[r]["tape_dist_to_goal_m"]) for r in runs]
    odo, secs, rate = [], [], []
    for r in runs:
        s = json.loads((Q1 / "results" / "deploy" / r / "summary.json").read_text())
        odo.append(s["final_dist_m"])
        secs.append(s["seconds"])
        rate.append(100 * s["intervention_rate"])
    colors = {"G1": "#2b6cb0", "G2": "#2f855a", "G3": "#b83280", "G4": "#dd6b20"}
    c = [colors[r[:2]] for r in runs]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9))
    x = np.arange(len(runs))
    ax[0].bar(x, tape, color=c)
    for i, v in enumerate(tape):
        if v < 0.02:
            ax[0].text(i, 0.015, "0", ha="center", fontsize=6)
    ax[0].axhline(0.35, color="#c53030", ls="--", lw=1)
    ax[0].text(len(runs) - 0.5, 0.37, "0.35 m success", ha="right", fontsize=6.5, color="#c53030")
    ax[0].set(ylabel="tape distance to mark (m)", title="Final distance (tape)")
    ax[1].bar(x, secs, color=c)
    ax[1].set(ylabel="seconds", title="Run time")
    ax[2].bar(x, rate, color=c)
    for i, v in enumerate(rate):
        if v < 1:
            ax[2].text(i, 1, "0", ha="center", fontsize=6)
    ax[2].set(ylabel="% of steps changed", title="Safety-layer interventions")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([r.replace("_try", " #") for r in runs], rotation=90, fontsize=6)
    save(fig, "final_q1_real_tape.png")
    return dict(zip(runs, zip(tape, odo, secs, rate)))


def q1_openloop_sim_vs_real():
    o = {k: json.loads((Q1 / "results" / "openloop" / f"{f}.json").read_text())
         for k, f in (("sim", "main_s0_h50"), ("real", "main_s0_real_h50_h50"))}
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for k, col, lab in (("sim", "#2b6cb0", "2-D twin test episodes"), ("real", "#c53030", "real Go2 teleop episodes")):
        y = np.array(o[k]["lidar_mae_m"])
        n = np.array(o[k]["count"])
        xs = np.arange(1, len(y) + 1)[n >= 5]
        ax.plot(xs, y[n >= 5], color=col, label=f"world model, {lab}")
        ax.plot(xs, np.array(o[k]["baseline_hold_last_lidar_mae_m"])[n >= 5], "--", color=col, lw=0.9,
                label=f"hold the last scan, {lab}")
        ax.axhline(o[k]["posterior_recon_lidar_mae_m"], color=col, ls=":", lw=0.9)
    ax.set(xlabel="imagined steps after 10 real steps of context (0.1 s each)", ylabel="LiDAR mean abs error (m)",
           title="Open-loop LiDAR prediction of main_s0 (dotted: reconstruction floor)")
    ax.legend(fontsize=6.5)
    save(fig, "final_q1_openloop_sim_real.png")


def frames_strip(src, idx, labels, name, title=None, crop=None):
    rd = iio.get_reader(str(src))
    fr = [f for f in rd]
    rd.close()
    idx = [min(i if i >= 0 else len(fr) + i, len(fr) - 1) for i in idx]
    fig, ax = plt.subplots(1, len(idx), figsize=(7.4, 7.4 / len(idx) * fr[0].shape[0] / fr[0].shape[1] + 0.45))
    for a, i, lab in zip(ax, idx, labels):
        im = fr[i][..., :3]
        if crop:
            im = im[crop[0]:crop[1], crop[2]:crop[3]]
        a.imshow(im)
        a.set_title(lab, fontsize=7.5)
        a.axis("off")
    if title:
        fig.suptitle(title, fontsize=8.5)
    save(fig, name)
    return len(fr)


def q2_train_loss():
    """results/train/<run>/train.csv of the five fine-tunes."""
    R = Q2 / "results" / "train"
    def rd(run):
        rows = list(csv.DictReader(open(R / run / "train.csv")))
        return np.array([float(r["step"]) for r in rows]), np.array([float(r["loss"]) for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    s, l = rd("sim_only_cpu")
    ax[0].plot(s, l, label="sim_only_cpu (steps 0-500)")
    s2, l2 = rd("sim_only_cpu2")
    ax[0].plot(s2 + 500, l2, label="sim_only_cpu2 (500-1,500)")
    ax[0].set(yscale="log", xlabel="training step (batch 8)", ylabel="flow-matching loss", title="CPU fine-tune (4 cores)")
    off = 0
    for run, col in (("sim_only_gpu", "#2b6cb0"), ("sim_real_v2_gpu", "#2f855a"), ("sim_real_v3_gpu", "#c53030")):
        s, l = rd(run)
        ax[1].plot(s + off, l, color=col, label=run)
        off += json.loads((R / run / "done.json").read_text())["steps"]
    ax[1].set(yscale="log", xlabel="cumulative training step (batch 32)", title="GPU fine-tunes (RTX 4000 Ada)")
    for a in ax:
        a.legend(fontsize=6.5)
    save(fig, "final_q2_train_loss.png")


def q2_sim_results():
    """results/eval/expert_<split>.json and sim2_<tag>.json (the 1,500-step CPU model)."""
    E = Q2 / "results" / "eval"
    def s(name):
        d = json.loads((E / f"{name}.json").read_text())["summary"]
        return d["success"], d["episodes"]
    groups = [("test_place", "expert_test_place", "sim2_test_place"), ("test_phrase", "expert_test_phrase", "sim2_test_phrase"),
              ("test_scene", "expert_test_scene", "sim2_test_scene"), ("test_scene\nblank instr.", None, "sim2_blank_test_scene"),
              ("test_scene\nshuffled instr.", None, "sim2_shuffled_test_scene"), ("train", None, "sim2_train")]
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    x = np.arange(len(groups))
    for i, (lab, e, v) in enumerate(groups):
        if e:
            se, ne = s(e)
            ax.bar(i - 0.2, 100 * se, 0.4, color="#a0aec0", label="expert (knows the target position)" if i == 0 else None)
            ax.text(i - 0.2, 100 * se + 2, f"{100 * se:.0f}%\nn={ne}", ha="center", fontsize=6)
        sv, nv = s(v)
        ax.bar(i + 0.2, 100 * sv, 0.4, color="#2b6cb0", label="SmolVLA, 1,500 CPU steps" if i == 0 else None)
        ax.text(i + 0.2, 100 * sv + 2, f"{100 * sv:.0f}%\nn={nv}", ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax.set(ylabel="success (%)", ylim=(0, 118), title="Closed-loop simulator evaluation")
    ax.legend(fontsize=6.5, loc="upper right")
    save(fig, "final_q2_sim_results.png")


def main():
    diagram_q1()
    q2_train_loss()
    q2_sim_results()
    diagram_q2()
    q1_real_tape()
    q1_openloop_sim_vs_real()
    frames_strip(Q1 / "results" / "deploy" / "G2_try8" / "front.mp4", [0, 30, 90, 165],
                 ["t = 0 s: box on the line", "t = 3.0 s: safety layer slows, steps left",
                  "t = 9.0 s: past the box", "t = 16.5 s: at the mark"], "final_q1_dogcam_G2.png")
    frames_strip(Q1 / "media" / "q1_mission_dreamer_csi_warehouse_ep8.mp4", [20, 100, 160, 220],
                 ["t = 2.0 s", "t = 10.0 s", "t = 16.0 s", "t = 22.0 s (goal reached)"], "final_q1_mission_warehouse.png")
    frames_strip(Q2 / "media" / "expert_demos.mp4", [40, 120, 600, 760],
                 ["'head to the trash can that is black'", "expert stops facing it", "'head to the cone that is orange'",
                  "expert stops facing it"], "final_q2_expert.png", crop=(0, 480, 0, 560))
    frames_strip(Q2 / "media" / "vla_test_scene.mp4", [60, 240, 420, 600],
                 ["t = 4.5 s", "t = 22.5 s", "t = 40 s: time limit, 3.18 m short", "next episode: 'the brown chair'"],
                 "final_q2_vla_sim.png")
    frames_strip(Q2 / "results" / "deploy" / "L2_sim_real_v3_det_12" / "front.mp4", [0, 150, 300, 370],
                 ["step 0", "step 150", "step 300", "step 370 of 378: arrived, 0.70 m (tape)"], "final_q2_real_bin.png")

if __name__ == "__main__":
    main()
