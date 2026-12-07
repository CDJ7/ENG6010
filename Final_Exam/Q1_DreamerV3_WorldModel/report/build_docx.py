"""Build report/Q1_report.docx from the result files (no number is typed in by hand: tables are filled from
results/summary.json, results/eval_mujoco/*.json, results/timing.json and training_data/stats.json).

    python scripts/make_plots.py && python report/build_docx.py [--render]

--render also converts the report to PDF and page PNGs (report/pages/) to check the layout.
Interpretation paragraphs live in report/discussion.json (written after reading the results); sections whose
inputs are missing say so instead of showing numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

Q1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q1.parent))
from common.docx_report import Report, render_pages  # noqa: E402

R = Q1 / "results"
P = R / "plots"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def f(x, d=2, pct=False):
    if x is None:
        return "–"
    if pct:
        return f"{100 * x:.0f} %"
    return f"{x:.{d}f}"


def text(D, key, default=None):
    v = (D or {}).get(key)
    return v if v else (default or f"[{key}: to be written from the results]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="unused")
    a = ap.parse_args()
    S = load(R / "summary.json") or {}
    T = load(R / "timing.json") or {}
    stats = load(Q1 / "training_data" / "stats.json") or {}
    D = load(Q1 / "report" / "discussion.json") or {}

    rep = Report("Q1: A DreamerV3 World Model for Goal-Reaching Navigation on the Unitree Go2",
                 "ENG 6010 AI in Robotics: Final Exam", "Code, data and logs: github.com/CDJ7/ENG6010, Final_Exam/Q1_DreamerV3_WorldModel")

    rep.h1("1. Summary")
    rep.p(text(D, "summary"))

    rep.h1("2. Task, observations, actions and reward")
    rep.p("The Go2 must walk to a goal point 1.5–6 m away in a building with furniture and random obstacles, at 10 Hz, "
          "and stop within **0.35 m** of it without touching anything. The policy is trained in a fast 2-D twin of the Go2 "
          "with domain randomisation and tested, never trained, in the full MuJoCo Go2 (legged locomotion policy, simulated "
          "L1 LiDAR) through the same session code as the real dog, in three buildings never seen in training.")
    rep.table(["Observation key", "Size", "Content"],
              [["lidar", "36", "nearest return per 10° sector (body frame), clipped to 3 m"],
               ["goal", "2", "[ρ, θ] distance and bearing of the goal; θ enters as sin/cos"],
               ["vel", "3", "measured [vx, vy, wz] (finite difference of odometry in MuJoCo / on the dog)"],
               ["prev_action", "3", "a(t−1) in [−1, 1]"]], caption="Observation x(t) (45 numbers after flattening).",
              widths=[1.3, 0.6, 4.6])
    rep.table(["Action", "Mapping", "Range"],
              [["a0 → vx", "(a0 + 1)/2 × 0.3 m/s", "0 … 0.3 m/s"], ["a1 → vy", "a1 × 0.15 m/s", "±0.15 m/s"],
               ["a2 → wz", "a2 × 0.5 rad/s", "±0.5 rad/s"]], caption="Action scaling (clamped to the project limits).",
              widths=[1.2, 2.5, 2.0])
    sp = stats.get("sim_prefill", {})
    rep.table(["Reward term", "Value", "Typical size"],
              [["progress", "1.0 × decrease of the geodesic distance (m)", "≈ 0.03 per step at full speed"],
               ["time", "−0.005 per step", "0.005"], ["collision", "−10, episode ends", "10"],
               ["arrival", "+10, episode ends", "10"]],
              caption=f"Reward terms with deliberately different scales (dense-term median |r| = "
                      f"{sp.get('dense_reward_abs_median', '–')}, `training_data/stats.json`).", widths=[1.2, 3.0, 2.2])

    rep.h1("3. DreamerV3 implementation")
    rep.p("A compact PyTorch re-implementation following the paper and danijar/dreamerv3, sized for a 4-core CPU.")
    rep.table(["Component", "Implementation"],
              [["Encoder / decoder", "MLPs (2 × 128, LayerNorm, SiLU); inputs and reconstruction targets in **symlog** space"],
               ["Sequence model", "GRU h(t) = f(h(t−1), z(t−1), a(t−1)), 256 units"],
               ["Stochastic state", "32 categorical variables × 32 classes, 1 % unimix, straight-through gradients"],
               ["Reward and critic", "**two-hot** over 255 bins uniform in symlog space on [−20, 20], zero-initialised output layer"],
               ["KL", "dynamics 0.5 × max(1, KL[sg(q)‖p]) + representation 0.1 × max(1, KL[q‖sg(p)])"],
               ["Imagination", "H = 15 from 256 posterior states; λ-returns (γ 0.997, λ 0.95)"],
               ["Actor", "bounded normal, REINFORCE with advantages / max(1, S), S = EMA of the 5–95 % return range; entropy 3e-4"],
               ["Critic", "two-hot NLL of λ-returns + regulariser toward a slow EMA critic (0.02)"],
               ["Replay / schedule", "5,000 random prefill steps; batches 16 × 64; one update every 2 env steps"]],
              caption="DreamerV3 components as implemented (`dreamer/`).", widths=[1.6, 4.9])

    rep.h1("4. Compute")
    hz = T.get("horizon", {})
    rep.table(["Horizon H", "s / update", "extra RAM / update (MB)"],
              [[h, f(hz[h].get("update_s"), 3), f(hz[h].get("update_mem_mb"), 0)] for h in sorted(hz, key=int)],
              caption="Cost of one update vs imagination horizon on the CPU (`results/timing.json`).", widths=[1.5, 1.5, 2.2])
    rep.p(text(D, "compute"))

    rep.h1("5. Learning and held-out evaluation")
    m = S.get("main", {})
    if m.get("seeds"):
        rep.table(["Seed", "env steps", "2-D success", "2-D collision", "2-D SPL", "wall time (h)"],
                  [[s, int(v["env_steps"]), f(v["success"], pct=True), f(v["collision"], pct=True), f(v["spl"]),
                    f(v["wall_h"], 1)] for s, v in sorted(m["seeds"].items())],
                  caption="Main runs at the last evaluation (30 fixed held-out 2-D episodes, `results/runs/main_s*/eval.csv`).")
        rep.figure(Q1 / m["plot"], "Learning curves of the three main seeds.")
        if m.get("wm_plot"):
            rep.figure(Q1 / m["wm_plot"], "World-model losses and actor entropy during training.")
    for slot, cap, figcap in (
            ("mujoco", "Held-out MuJoCo evaluation, standard set: 20 episodes in each of csi_office, csi_apartment, "
                       "csi_warehouse (`results/eval_mujoco/<policy>.json`). dreamer2d = the same episodes in the 2-D twin.",
             "Held-out MuJoCo evaluation (standard set) against the baselines."),
            ("mujoco_hard", "Harder held-out set (`scripts/evaluate.py --hard`): goals 4–10 m away (training used 1.5–6 m), "
                            "0.55 m start / goal clearance; same buildings, different episodes (`results/eval_mujoco/*_hard.json`).",
             "Harder held-out set (goals 4–10 m).")):
        mj = S.get(slot, {}).get("table", {})
        if not mj:
            if slot == "mujoco":
                rep.p("[MuJoCo evaluation not run yet.]", italic=True)
            continue
        suf = "_hard" if slot == "mujoco_hard" else ""
        order = [k + suf for k in ("random", "planner", "dreamer_main_s0", "dreamer_main_s1", "dreamer_main_s2",
                                   "dreamer_safety_main_s0", "dreamer2d_main_s0")]
        ks = [k for k in order if k in mj] + [k for k in mj if k not in order]
        rep.table(["Policy", "episodes", "success", "collision", "SPL", "time to goal (s)", "interventions / ep",
                   "median shortest path (m)"],
                  [[k, mj[k]["episodes"], f(mj[k]["success_rate"], pct=True), f(mj[k]["collision_rate"], pct=True),
                    f(mj[k]["spl"]), f(mj[k]["time_to_goal_s"], 1), f(mj[k].get("interventions_per_episode"), 1) if ("safety" in k or "planner" in k) else "–",
                    f(mj[k].get("shortest_m_median"), 2)] for k in ks], caption=cap, font=8,
                  widths=[1.9, 0.6, 0.6, 0.65, 0.5, 0.7, 0.8, 0.8])
        rep.figure(Q1 / S[slot]["plot"], figcap)
    rep.p(text(D, "results"))

    rep.h1("6. Ablations")
    for key, title, names in (("latent", "6.1 Latent: categorical z + GRU h vs a single Gaussian vs no h", None),
                              ("symlog", "6.2 Symlog / two-hot vs MSE (and rewards × 100)", None),
                              ("horizon", "6.3 Imagination horizon", None)):
        rep.h2(title)
        A = S.get(key, {})
        tab = A.get("table", {})
        if tab:
            rep.table(["Variant", "seeds", "success", "per seed", "collision", "SPL", "s / update"],
                      [[k, v["seeds"], f(v["success"], pct=True), ", ".join(f(x, pct=True) for x in v["success_per_seed"]),
                        f(v["collision"], pct=True), f(v["spl"]), f(v.get("update_s"), 3)] for k, v in tab.items()],
                      caption=f"2-D evaluation at {A.get('at_env_steps', 25000):,} env steps (30 episodes per seed). s / update is the "
                              "training average with 3 runs sharing the CPU (`train.csv`); idle-machine costs are in section 4."
                              + (" H = 200 ran 2,000 steps only (cost measurement)." if key == "horizon" else ""))
        for pk in ("plot", "bar_plot"):
            if A.get(pk):
                rep.figure(Q1 / A[pk], f"{title.split(' ', 1)[1]}.")
        rep.p(text(D, key))

    rep.h1("7. World-model quality: open-loop prediction")
    if S.get("horizon", {}).get("openloop"):
        Hz = S["horizon"]
        o = Hz["openloop"]
        rows = [["world model (prior rollout)", *[f(v, 3) for v in o.values()]]]
        for key, lab in (("baseline_hold_last", "baseline: hold the last real scan"),
                         ("baseline_mean_scan", "baseline: mean scan of the test set")):
            if Hz.get(key):
                rows.append([lab, *[f(Hz[key].get(k), 3) for k in o]])
        rep.table(["LiDAR MAE (m) at imagined step", *[k.replace("step", "") for k in o]], rows,
                  caption="Open-loop LiDAR error of main_s0 on 40 held-out 2-D test episodes "
                          f"(`results/openloop/main_s0_h200.json`). Reconstruction error with every observation seen: "
                          f"{f(Hz.get('posterior_recon_lidar_mae_m'), 3)} m.")
    rep.figure(P / "q1_dream_vs_real_sim_frames.png", "Real (left), imagined (middle) and overlaid (right) LiDAR at open-loop steps 1, 10 and the last step (`scripts/dream_video.py`).", width_in=5.5)
    rep.p(text(D, "openloop"))

    rep.page_break()
    rep.h1("8. Real Go2")
    RR = load(Q1 / "media" / "q1_real_runs.json")
    if RR:
        rows, tot = [], [0, 0, 0]
        for g, runs in RR.items():
            tape = [float(r["tape_dist_to_goal_m"]) for r in runs if r.get("tape_dist_to_goal_m")]
            arr = sum(r["result"] == "arrived" for r in runs)
            ok = sum(t <= 0.35 for t in tape)
            tot = [tot[0] + len(runs), tot[1] + arr, tot[2] + ok]
            rows.append([g, len(runs), f"{arr}/{len(runs)}", f"{ok}/{len(runs)}", ", ".join(f(t) for t in tape),
                         ", ".join(f"{r['seconds']:.0f}" for r in runs if r["result"] == "arrived")])
        rows.append(["total", tot[0], f"{tot[1]}/{tot[0]}", f"{tot[2]}/{tot[0]}", "", ""])
        rep.table(["Goal", "runs", "arrived (odometry)", "within 0.35 m (tape)", "tape distance (m)", "time to arrive (s)"], rows,
                  caption="DreamerV3 (main_s0) + Phase 2 safety layer on the real Go2, session s1 (6 Dec 2026). Goal mark 3.0 m "
                          "ahead of S; G1 no obstacles, G2 a box on the line, G3 a ~1 m gap between two boxes, G4 a chair and a "
                          "bin. No contact, no take-over (`media/q1_real_runs.json`, `real/lab_sheet_s1.csv`, `results/deploy/`).")
        rep.figure(Q1 / "media" / "q1_real_runs.png", "Paths of the counted runs from the dog's odometry (S at the origin, "
                   "grid 0.5 m; circle = 0.35 m success radius; red dots = the safety layer changed the command). Obstacles "
                   "are not drawn (not measured). Replay videos: `media/q1_real_G1.mp4`–`G4.mp4`.", width_in=3.2)
    OR = load(R / "openloop" / "main_s0_real_h50_h50.json")
    if OR:
        idx = [0, 9, 24, 49]
        rows = [["world model on real episodes", *[f(OR["lidar_mae_m"][k], 3) for k in idx]],
                ["baseline: hold the last real scan", *[f(OR["baseline_hold_last_lidar_mae_m"][k], 3) for k in idx]],
                ["baseline: mean scan", *[f(OR["baseline_mean_scan_lidar_mae_m"][k], 3) for k in idx]]]
        rep.table(["LiDAR MAE (m) at imagined step", "1", "10", "25", "50"], rows,
                  caption=f"Open-loop prediction of main_s0 on the {OR['episodes']} real teleop episodes (10 steps of context, "
                          f"real actions; `results/openloop/main_s0_real_h50_h50.json`). Reconstruction floor: "
                          f"{f(OR['posterior_recon_lidar_mae_m'], 3)} m.")
    rep.p(text(D, "real", "No real-dog runs yet."))

    rep.h1("9. Discussion and limitations")
    rep.p(text(D, "discussion"))

    rep.h1("10. References")
    rep.bullets(["D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap, Mastering diverse control tasks through world models, "
                 "Nature 640 (2025); arXiv:2301.04104. Code: github.com/danijar/dreamerv3.",
                 "D. Hafner et al., Mastering Atari with discrete world models (DreamerV2), ICLR 2021.",
                 "Go2 simulation, Phase 2 navigation stack and real-robot session: github.com/CDJ7/Unitree-Dog-Claude-Dog-."])
    out = rep.save(Q1 / "report" / "Q1_report.docx")
    print("wrote", out)
    if a.render:
        pdf, pages = render_pages(out, Q1 / "report" / "pages")
        print(pdf, len(pages), "pages")


if __name__ == "__main__":
    main()
