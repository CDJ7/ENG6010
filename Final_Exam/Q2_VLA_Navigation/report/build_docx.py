"""Build report/Q2_report.docx from the result files (tables filled from training_data/stats.json,
results/train/*, results/eval/*.json; no number typed by hand).

    python report/build_docx.py [--render]

Interpretation paragraphs live in report/discussion.json (written after reading the results).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q2.parent))
from common.docx_report import Report, render_pages  # noqa: E402

R = Q2 / "results"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def f(x, d=2, pct=False):
    if x is None:
        return "–"
    return f"{100 * x:.0f} %" if pct else f"{x:.{d}f}"


def text(D, key, default=None):
    v = (D or {}).get(key)
    return v if v else (default or f"[{key}: to be written from the results]")


def train_plot(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 2.8))
    any_ = False
    for r in runs:
        p = R / "train" / r / "train.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(open(p)))
        ax.plot([int(x["step"]) for x in rows], [float(x["loss"]) for x in rows], label=r)
        any_ = True
    if not any_:
        plt.close(fig)
        return None
    ax.set(xlabel="training step", ylabel="flow-matching loss", yscale="log", title="SmolVLA fine-tuning loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="unused")
    a = ap.parse_args()
    st = load(Q2 / "training_data" / "stats.json") or {}
    D = load(Q2 / "report" / "discussion.json") or {}
    tim = load(R / "train" / "timing_cpu.json")

    rep = Report("Q2: Language-Instructed Navigation to Objects with SmolVLA on the Unitree Go2",
                 "ENG 6010 AI in Robotics: Final Exam", "Code, data and logs: github.com/CDJ7/ENG6010, Final_Exam/Q2_VLA_Navigation")
    rep.h1("1. Summary")
    rep.p(text(D, "summary"))

    rep.h1("2. Task and design")
    rep.p("The Go2 receives an instruction such as *go to the red box* and must stop in front of that object (centre within "
          "**0.75 m** of its edge, facing it: of the objects within ±35° of its heading, the target is the closest) among 3–5 objects that often share its colour or "
          "type. Following NaVILA's two-level split, the VLA is the high level (body-velocity commands at 10 Hz from the front "
          "camera, the state and the instruction) and the Go2's own locomotion controller is the low level; Phase 2's LiDAR "
          "safety layer filters every command (stop at a 0.40 m nose gap).")
    rep.table(["Part", "Choice"],
              [["Model", "SmolVLA (`lerobot/smolvla_base`, 450 M parameters; action expert 99.9 M trained, VLM frozen)"],
               ["Software", "LeRobot 0.7.0, transformers 5.22.2, torch 2.15"],
               ["Input", "front camera 320 × 240 (as camera1; two empty camera slots masked), state (6), instruction"],
               ["Output", "chunk of 50 commands [vx, vy, wz] (5 s); 10 executed, then re-planned"],
               ["Safety", "Phase 2 SafetyLayer(real_safety_config) after the VLA, clamping to vx −0.1…0.3, vy ±0.15, wz ±0.5"]],
              caption="System design.", widths=[1.2, 5.3])

    rep.h1("3. Data")
    rs = st.get("raw_sim", {})
    rows = [[s, v.get("episodes", 0), v.get("frames", 0), f(v.get("expert_success_rate"), pct=True),
             ", ".join(v.get("scenes", {}).keys()) or "–"] for s, v in rs.items()]
    rep.table(["Split", "episodes", "frames", "expert success", "scenes"], rows,
              caption="Expert demonstrations in MuJoCo (`training_data/stats.json`).", widths=[1.1, 0.8, 0.8, 1.0, 2.8])
    for name, cap in (("example_frames.png", "Front-camera frames of four training demonstrations (first, middle, last)."),
                      ("trajectories.png", "Expert paths (blue) to the target (outlined) among distractors."),
                      ("lengths_targets.png", "Episode lengths and target objects in the training split.")):
        rep.figure(Q2 / "training_data" / "plots" / name, cap, width_in=5.8)
    rep.p(text(D, "data", " "))

    rep.h1("4. Fine-tuning")
    if tim:
        tr = tim.get("train", {})
        rep.table(["batch size", "s / step", "samples / s"],
                  [[b, f(v["step_s_mean"], 2), f(v["samples_per_s"], 2)] for b, v in tr.items()],
                  caption=f"SmolVLA training cost on this CPU ({tim['threads']} threads; load average at the start "
                          f"{tim['loadavg_start'][0]:.1f}; `results/train/timing_cpu.json`). One chunk prediction: "
                          f"{f(tim['inference'].get('chunk_s_mean'), 2)} s.")
    runs = sorted(p.name for p in (R / "train").glob("*") if p.is_dir() and not p.name.startswith("_"))
    rr = []
    for r in runs:
        cfg = load(R / "train" / r / "config.json") or {}
        done = load(R / "train" / r / "done.json") or {}
        rr.append([r, cfg.get("dataset", "–"), cfg.get("steps", "–"), cfg.get("batch_size", "–"),
                   f(done.get("final_loss"), 3), f((done.get("wall_s") or 0) / 3600, 1) if done else "running"])
    if rr:
        rep.table(["Run", "dataset", "steps", "batch", "final loss", "wall time (h)"], rr,
                  caption="Fine-tuning runs (`results/train/<run>/`).")
    p = train_plot(runs, R / "plots" / "train_loss.png")
    if p:
        rep.figure(p, "Training loss.", width_in=5.0)
    rep.p(text(D, "training"))

    rep.h1("5. Closed-loop evaluation in simulation")
    ev = {}
    sys.path.insert(0, str(Q2 / "scripts"))
    from evaluate import summarize                               # same summary as scripts/evaluate.py
    ex = load(R / "eval" / "expert_test_scene.json")
    feasible = {e["index"] for e in ex["episodes"] if e["success"]} if ex else set()
    for p in sorted((R / "eval").glob("*.json")):
        z = load(p)
        if z and "summary" in z:
            ev[p.stem] = z["summary"]
            if p.stem.endswith("_test_scene") and not p.stem.startswith("expert") and feasible:   # episodes the expert solves
                sub = [e for e in z["episodes"] if e["index"] in feasible]
                if sub and len(sub) < len(z["episodes"]):
                    ev[p.stem + " (expert-solvable)"] = summarize(sub)
    ev = {k: v for k, v in ev.items() if "clip" not in k}                 # single re-runs for videos are not results
    tags = [("expert_", "expert"), ("sim2_blank_", "SmolVLA 1.5k, blank instr."), ("sim2_shuffled_", "SmolVLA 1.5k, shuffled instr."),
            ("sim2_", "SmolVLA 1.5k"), ("sim_only_", "SmolVLA 0.5k (diagnostic)")]
    splits = ["test_scene", "test_place", "test_phrase", "val", "train"]

    def label(k):
        for pre, name in tags:
            if k.startswith(pre):
                rest = k[len(pre):]
                return name + ", " + rest.replace(" (expert-solvable)", " (expert-solvable)")
        return k

    def order(k):
        for i, (pre, _) in enumerate(tags):
            if k.startswith(pre):
                rest = k[len(pre):].split(" ")[0]
                return (i, splits.index(rest) if rest in splits else 9, k)
        return (99, 0, k)
    ev = {label(k): ev[k] for k in sorted(ev, key=order)}
    if ev:
        rep.table(["Policy, split", "episodes", "success (±95 %)", "wrong object", "collision", "SPL", "interventions / ep",
                   "chunk latency (s)"],
                  [[k, v["episodes"], f"{f(v['success'], pct=True)} ± {f(v.get('success_ci95'), pct=True)}",
                    f(v.get("wrong_object"), pct=True), f(v.get("collision"), pct=True), f(v.get("spl")),
                    f(v.get("interventions"), 1), f((v.get("latency_chunk_ms_mean") or 0) / 1000, 2)
                    if v.get("latency_chunk_ms_mean") else "–"] for k, v in ev.items()],
                  caption="Closed-loop results (`results/eval/<tag>_<split>.json`). The expert knows the target position. "
                          "*expert-solvable*: only the test_scene episodes the expert solves.",
                  font=8, widths=[2.1, 0.6, 0.9, 0.6, 0.6, 0.45, 0.8, 0.7])
    else:
        rep.p("[Evaluation not run yet.]", italic=True)
    rep.p(text(D, "results"))

    rep.h2("5.1 Offline: does the model predict the expert's command?")
    orow = []
    for split in ("val", "train"):
        z = load(R / "eval" / f"offline_actions_{split}.json")
        if not z:
            continue
        named = [(k.replace("_", " "), v) for k, v in z["baselines"].items()] + \
                [(("SmolVLA " + ("500" if "sim_only_cpu/" in k else "1,500") + " steps"), v) for k, v in z["checkpoints"].items()]
        for k, v in named:
            orow.append([split, k, f(v["mae_vx"], 3), f(v["mae_wz"], 3), f(v["turn_direction_agree"], pct=True)])
    if orow:
        rep.table(["split", "predictor", "MAE vx (m/s)", "MAE wz (rad/s)", "turns the right way"], orow,
                  caption="First predicted command vs the expert's on demo frames (every 15th frame of 6 demos; "
                          "`scripts/offline_actions.py`, `results/eval/offline_actions_<split>.json`). The previous "
                          "command is part of the model's state input.", widths=[0.7, 2.6, 1.1, 1.1, 1.2], font=8)
        rep.p(text(D, "offline"))

    rep.h1("6. Real Go2")
    rep.p(text(D, "real", "No real-dog runs yet. `real/record_demos.py` (sensors only) and `real/deploy.py` (VLA + safety layer, "
                          "operator stop, stop-and-think while a chunk is computed on a CPU) are tested in simulation; "
                          "`real/LAB_CHECKLIST.md` lists the lab session."))
    rep.h1("7. Discussion and limitations")
    rep.p(text(D, "discussion"))
    rep.h1("8. References")
    rep.bullets(["M. Shukor et al., SmolVLA: A vision-language-action model for affordable and efficient robotics, "
                 "arXiv:2506.01844, 2025.", "LeRobot, github.com/huggingface/lerobot (v0.7.0).",
                 "A.-C. Cheng et al., NaVILA: Legged robot vision-language-action model for navigation, arXiv:2412.04453, 2024.",
                 "C. Wen et al., Fighting copycat agents in behavioral cloning from observation histories, NeurIPS 2020.",
                 "P. de Haan, D. Jayaraman, S. Levine, Causal confusion in imitation learning, NeurIPS 2019.",
                 "S. Ross, G. Gordon, D. Bagnell, A reduction of imitation learning and structured prediction to no-regret online learning (DAgger), AISTATS 2011.",
                 "Go2 simulation, Phase 2 navigation stack and real-robot session: github.com/CDJ7/Unitree-Dog-Claude-Dog-."])
    out = rep.save(Q2 / "report" / "Q2_report.docx")
    print("wrote", out)
    if a.render:
        pdf, pages = render_pages(out, Q2 / "report" / "pages")
        print(pdf, len(pages), "pages")


if __name__ == "__main__":
    main()
