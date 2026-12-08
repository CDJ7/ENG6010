"""Figures for the combined Final Exam report that the question folders do not already have.

    ~/venv_vla/bin/python report/make_figures.py
Numbers are read from the files named below (no typed-in results except the detector recall, measured
7 Dec on the 46 real demos and recorded in Q2_VLA_Navigation/results/deploy/NOTES.md).
"""
import csv
import json
from pathlib import Path

import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FE = Path(__file__).resolve().parents[1]
Q2 = FE / "Q2_VLA_Navigation"
OUT = FE / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# 1. Part B by tape (real/lab_sheet_s1.csv, tag sim_real_v3_det)
rows = [r for r in csv.DictReader(open(Q2 / "real" / "lab_sheet_s1.csv")) if r["checkpoint"] == "sim_real_v3_det"]
objs = ["black backpack", "blue bin", "red box"]
ok = [sum(r["success(y/n)"].strip() == "y" for r in rows if r["target"] == o) for o in objs]
n = [sum(r["target"] == o for r in rows) for o in objs]
fig, ax = plt.subplots(figsize=(5.2, 2.6))
ax.bar(objs, n, color="#dddddd", label="runs")
ax.bar(objs, ok, color=["#2e9e5b", "#2e9e5b", "#d9534f"], label="successes (nose within 0.75 m, tape)")
for i, (a, b) in enumerate(zip(ok, n)):
    ax.text(i, b + 0.05, f"{a} / {b}", ha="center")
ax.set_ylim(0, 3.2); ax.set_ylabel("runs"); ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax.set_title(f"Real Go2, SmolVLA v3 + YOLO-World guidance: {sum(ok)} / {sum(n)}")
fig.tight_layout(); fig.savefig(OUT / "q2_partb_results.png", dpi=150); plt.close(fig)

# 2. Offline turn-direction agreement on the 11 held-out real demos
old = json.load(open(Q2 / "results/eval/offline_actions_real_test_old_models.json"))
new = json.load(open(Q2 / "results/eval/offline_actions_real_test_sim_real_v3.json"))
pick = lambda d, key: next(v for k, v in d["checkpoints"].items() if key in k)  # noqa: E731
items = [("sim only", pick(old, "sim_only_gpu")), ("sim+real\n(wrong frame)", pick(old, "sim_real_gpu/")),
         ("sim+real v2", pick(new, "sim_real_v2_gpu")), ("sim+real v3", pick(new, "sim_real_v3_gpu")),
         ("repeat previous\ncommand", new["baselines"]["repeat_previous_command"])]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
for ax, key, title in [(axs[0], "turn_direction_agree", "turn direction right"),
                       (axs[1], "walk_direction_within_45deg", "walk direction within 45 deg")]:
    v = [100 * it[1][key] for it in items]
    ax.bar(range(len(items)), v, color=["#999999", "#d9534f", "#f0a030", "#f0a030", "#7b68ee"])
    ax.set_xticks(range(len(items)), [it[0] for it in items], fontsize=7, rotation=30, ha="right")
    for i, x in enumerate(v):
        ax.text(i, x + 1, f"{x:.0f}", ha="center", fontsize=8)
    ax.set_ylim(0, 105); ax.set_title(title, fontsize=10); ax.set_ylabel("% of frames")
fig.suptitle("Offline, 11 held-out real demos (every 10th frame)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "q2_offline_real.png", dpi=150); plt.close(fig)

# 3. Detector recall per object (NOTES.md, 7 Dec)
fig, ax = plt.subplots(figsize=(5.2, 2.4))
names = ["blue bin", "black backpack", "red box\n(as 'red box')", "red box\n(as 'red storage box')", "vacuum\n(any name)"]
vals, labs = [87, 50, 0, 30, 2], ["87", "50-66", "0", "30", "0-2"]   # backpack: 50 % (conf 0.25) to 66 % (0.15)
ax.bar(names, vals, color=["#2e9e5b", "#2e9e5b", "#d9534f", "#f0a030", "#d9534f"])
for i, (x, t) in enumerate(zip(vals, labs)):
    ax.text(i, x + 2, t, ha="center", fontsize=8)
ax.set_ylim(0, 100); ax.set_ylabel("% of frames"); ax.tick_params(axis="x", labelsize=7)
ax.set_title("YOLO-World finds the target (last 40 % of the real demos)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "q2_detector_recall.png", dpi=150); plt.close(fig)

# 4. Operator window, mid-run (run 10, "please approach the black backpack")
g = Q2 / "results/deploy/L2_sim_real_v3_det_10/gui.mp4"
L = [json.loads(l) for l in open(g.parent / "log.jsonl")]
k = next((i for i, r in enumerate(L) if r["mode"] == "detector" and i > len(L) * 0.3), len(L) // 2)
for i, f in enumerate(iio.get_reader(str(g))):
    if i == k:
        iio.imwrite(OUT / "q2_gui_frame.png", np.asarray(f))
        break
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
