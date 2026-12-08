"""Build report/Final_Exam_report.docx: the detailed ENG 6010 Final Exam report (both questions).

    ~/venv/bin/python report/make_final_figures.py      # figures/final_*.png (pipelines, real-run plots, frames)
    ~/venv_vla/bin/python report/make_figures.py        # figures/q2_*.png (Part B, detector, offline, GUI frame)
    ~/venv/bin/python report/build_report.py --render   # --render: also PDF + page PNGs in report/pages/

Structure: Part I answers Question 1 (DreamerV3 world model), Part II Question 2 (VLA navigation), each with
training data from the simulator and the real Go2, training, simulation results, real-dog results, the questions'
answers and the deliveries. Tables of results are read from the result files of the question folders; numbers
quoted in the text are copied from the files named next to them (the per-question READMEs give every source).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

FE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FE))
from common.docx_report import Report, render_pages  # noqa: E402

Q1, Q2 = FE / "Q1_DreamerV3_WorldModel", FE / "Q2_VLA_Navigation"
P1, FIG = Q1 / "results" / "plots", FE / "report" / "figures"
REPO = "github.com/CDJ7/ENG6010"
Q1_COUNTED = ["G1_try1", "G1_try2", "G1_try3", "G1_try5", "G2_try5", "G2_try6", "G2_try7", "G2_try8",
              "G3_try1", "G3_try2", "G3_try3", "G3_try4", "G3_try5", "G4_try6", "G4_try7", "G4_try8"]


def load(p):
    return json.loads(Path(p).read_text())


def pct(x):
    return "–" if x is None else f"{100 * x:.0f} %"


def num(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def fig(rep, path, caption, width=6.2):
    rep.figure(str(path), caption, width_in=width)


def mujoco_rows(S, slot):
    tab = S[slot]["table"]
    suf = "_hard" if slot == "mujoco_hard" else ""
    names = [("random", "random actions"), ("planner", "Phase 2 planner (LiDAR map + planner + safety layer)"),
             ("dreamer_main_s0", "DreamerV3 seed 0"), ("dreamer_main_s1", "DreamerV3 seed 1"),
             ("dreamer_main_s2", "DreamerV3 seed 2"), ("dreamer_safety_main_s0", "DreamerV3 seed 0 + safety layer"),
             ("dreamer2d_main_s0", "DreamerV3 seed 0 in the 2-D twin (same episodes)")]
    rows = []
    for k, lab in names:
        v = tab.get(k + suf)
        if v:
            iv = v.get("interventions_per_episode") if ("safety" in k or "planner" in k) else None
            rows.append([lab, pct(v["success_rate"]), pct(v["collision_rate"]), num(v["spl"]),
                         num(v["time_to_goal_s"], 1), num(iv, 1)])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    S = load(Q1 / "results" / "summary.json")
    T = load(Q1 / "results" / "timing.json")
    st1 = load(Q1 / "training_data" / "stats.json")
    rt1 = load(Q1 / "training_data" / "real_teleop" / "summary.json")
    st2 = load(Q2 / "training_data" / "stats.json")["raw_sim"]

    rep = Report("ENG 6010 Final Exam: Learning-Based Navigation on the Unitree Go2",
                 "Question 1: a DreamerV3 world model for goal reaching with obstacle avoidance · "
                 "Question 2: a vision-language-action model (SmolVLA) for instructed object navigation",
                 f"Code, data, logs and videos: {REPO}, folder Final_Exam/ · December 2026")

    # =========================================================================================== front matter
    rep.h1("Abstract")
    rep.p("This report answers both questions of the ENG 6010 final exam on the Unitree Go2 quadruped. For each "
          "question, training data was collected in simulation and on the real dog, a learned policy was trained, "
          "tested in simulation on settings it never saw, and then run on the real Go2 in the lab over Wi-Fi, behind "
          "a LiDAR safety layer and with an operator holding the remote; results on the real dog were measured "
          "with a tape.")
    rep.p("**Question 1.** A DreamerV3 agent written from scratch in PyTorch (an RSSM world model with a GRU "
          "deterministic state and a 32 × 32 categorical stochastic state, symlog and two-hot heads, KL balancing "
          "with free bits, and an actor-critic trained in 15-step imagination) learns to drive the Go2 to a goal "
          "point while avoiding obstacles, from a 36-sector LiDAR, the goal's distance and bearing, the measured "
          "velocity and the previous action. Trained only in a domain-randomised 2-D twin of the Go2 (60,000 "
          "environment steps, 7.6 h per seed on one CPU core), it reaches **95–100 %** success in the full MuJoCo "
          "Go2 simulator in three buildings it never saw (Phase 2 planner 95 %, random 10 %), **78–93 %** on routes "
          "of 4–10 m (planner 37 %), and on the real Go2 **14 of 16** runs stopped within 0.35 m of the taped goal, "
          "with no contact and no operator take-over. Three ablation studies answer the question's three theory "
          "items with measurements: the deterministic + categorical latent, symlog / two-hot heads, and the "
          "imagination horizon.")
    rep.p("**Question 2.** SmolVLA (450 M parameters, LeRobot 0.7.0) was fine-tuned to walk to the object an "
          "instruction names (\"go to the blue bin\"), first on 300 expert demonstrations collected in the MuJoCo "
          "Go2 simulator, then on 46 real demonstrations driven in the lab. A short CPU fine-tune reached only 2 of "
          "70 successes in simulation, and on the real dog the VLA alone did not reach its targets: offline analysis "
          "shows it mostly copies its previous command (the copycat problem of imitation learning). Combined with an "
          "open-vocabulary detector (YOLO-World) that grounds the named object, the system succeeded in **4 of 6** "
          "real runs (black backpack 2/2, blue bin 2/2, red box 0/2), with training and held-out phrasings alike.")
    rep.p("Every number in this report comes from a file written by a script in the repository; the file is named "
          "next to the number or in the table caption. Failures and invalid runs are reported, not hidden.",
          italic=True)

    rep.h1("Contents")
    rep.bullets([
        "1. Introduction and common platform",
        "Part I, Question 1: 2. Task · 3. Training data (simulator and real dog) · 4. The DreamerV3 implementation · "
        "5. Results in simulation · 6. Results on the real Go2 · 7. Answers to the three questions · "
        "8. Discussion · 9. Deliveries",
        "Part II, Question 2: 10. Task and design · 11. The VLA model · 12. Training data · 13. Training · "
        "14. Results in simulation · 15. Results on the real Go2 · 16. Discussion · 17. Deliveries",
        "18. Conclusions · 19. Reproducibility · 20. References",
    ])

    # =========================================================================================== 1. intro
    rep.h1("1. Introduction and common platform")
    rep.p("Both questions ask for a learned navigation policy on the Unitree Go2 and follow the same process: (1) "
          "collect training data in a simulator and on the real dog; (2) train the model; (3) test it in simulation "
          "on settings it never saw, against simple baselines; (4) run it on the real dog and measure the result; "
          "(5) deliver the data, the code, a README, this report and videos. The two questions differ in what the "
          "policy sees and how it learns. Question 1 learns from reward by reinforcement learning inside a learned "
          "world model (DreamerV3) and sees the world through the LiDAR only. Question 2 learns from "
          "demonstrations by imitation (a vision-language-action model) and sees the world through the front camera "
          "and an instruction in English.")
    rep.table(["", "Question 1: DreamerV3", "Question 2: SmolVLA"],
              [["Learning", "reinforcement learning in a learned world model", "imitation of demonstrations (flow matching)"],
               ["Input", "36-sector LiDAR, goal distance and bearing, velocity, previous action",
                "front camera image, velocity, previous command, the instruction text"],
               ["Output", "velocity command (vx, vy, wz) at 10 Hz", "velocity command (vx, vy, wz) at 10 Hz"],
               ["Simulator data", f"{st1['sim_prefill']['steps']:,} random warm-up steps + "
                f"{st1['sim_replay']['steps']:,} closed-loop steps (2-D Go2 twin)",
                f"{st2['train']['episodes']} expert demonstrations, {st2['train']['frames']:,} frames (MuJoCo Go2)"],
               ["Real-dog data", f"{rt1['episodes']} teleoperated drives, {rt1['steps']:,} steps",
                "46 teleoperated demonstrations, 13,849 frames"],
               ["Held-out simulation", "95–100 % success (3 seeds), 3 unseen buildings", "0–10 % (short CPU fine-tune)"],
               ["Real Go2", "14 / 16 runs within 0.35 m of the goal", "VLA alone 0 / 2; with YOLO-World guidance 4 / 6"]],
              caption="The two questions at a glance (sources in each part).", widths=[1.2, 2.6, 2.6])
    rep.h2("1.1 Robot, simulators and the link to the dog")
    rep.bullets([
        "**Robot.** Unitree Go2 with its built-in locomotion controller, which follows body-velocity commands "
        "Move(vx, vy, wz); both policies act at this level (10 Hz), so neither has to learn to walk. The project "
        "limits are 0.3 m/s forward, 0.15 m/s sideways and 0.5 rad/s turning.",
        "**Simulators.** A fast 2-D twin of the Go2 (Question 1 training, about 2,000 steps/s) and the full MuJoCo "
        "Go2 with a learned locomotion policy, simulated L1 LiDAR and front camera, driven through the same session "
        "code as the real dog (`RealGo2Session(SimLink(sim))`, from the Phase 2 repository). Both come from the "
        "course's Phase 2 project (github.com/CDJ7/Unitree-Dog-Claude-Dog-), which this work imports and never "
        "changes.",
        "**Real dog link.** In the lab the laptop reached the dog over the router by WebRTC (Wi-Fi, "
        "`common/wifi_link.py`): front camera, odometry, the LiDAR voxel map and Move commands at 10 Hz with a "
        "dead-man timeout.",
        "**Safety.** On the real dog every command of both policies passes Phase 2's geometric safety layer "
        "(`SafetyLayer(real_safety_config())`): forward motion stops at a 0.40 m nose gap and slows from 0.90 m, and "
        "turns that would sweep the body into an obstacle are blocked. The operator held the remote, and any key "
        "in the terminal (or SPACE/ESC in the Question 2 window) stopped the dog.",
        "**Compute.** Simulation training and evaluation ran in a cloud container with 4 CPU cores and no GPU; the "
        "Question 2 GPU fine-tunes ran on the lab laptop's 12 GB RTX 4000 Ada.",
    ])

    # =========================================================================================== PART I
    rep.page_break()
    rep.h1("Part I. Question 1: A DreamerV3 world model for goal reaching with obstacle avoidance")
    rep.h1("2. Task")
    rep.p("The Go2 must walk to a goal point 1.5–6 m away (geodesic distance) in a building with furniture and "
          "random boxes and cylinders, and stop with its centre within **0.35 m** of the goal, without touching "
          "anything, within 40 s (400 control steps at 10 Hz). Success rate, collision rate, SPL (success weighted "
          "by path length: shortest path / path taken for successful episodes) and time to goal are measured.")
    fig(rep, FIG / "final_q1_pipeline.png", "Question 1 system. Top: training in the 2-D twin; the replay buffer "
        "feeds the world model, the actor-critic learns only from the world model's imagined rollouts, and the "
        "actor drives the environment to collect new data. Bottom: deployment in MuJoCo and on the real Go2; the "
        "trained encoder and RSSM filter the real observations into the latent state, the actor outputs the "
        "action, and Phase 2's safety layer filters it.", 6.4)
    rep.h2("2.1 Observation, action and reward")
    rep.table(["Observation key", "Size", "Content"],
              [["lidar", "36", "nearest return per 10° sector in the body frame (0° = straight ahead), clipped to 3 m. "
                "In MuJoCo and on the dog: points of the L1 point cloud between about 0.1 and 0.6 m above the floor, "
                "binned into the 36 sectors by the same function"],
               ["goal", "2", "distance ρ (m) and bearing θ (rad, + = left) of the goal in the body frame; θ enters as sin θ, cos θ"],
               ["vel", "3", "measured (vx, vy, wz): lagged true velocity + noise in the twin; finite difference of the odometry pose in MuJoCo and on the dog"],
               ["prev_action", "3", "a(t−1) in [−1, 1]"]],
              caption="Observation x(t), 45 numbers after flattening (Q1 README section 3.1).", widths=[1.2, 0.5, 4.8])
    rep.table(["Action", "Mapping", "Range"],
              [["a0 → vx", "(a0 + 1) / 2 × 0.3 m/s", "0 … 0.3 m/s (no reversing: the LiDAR's blind spot is behind the dog)"],
               ["a1 → vy", "a1 × 0.15 m/s", "±0.15 m/s"], ["a2 → wz", "a2 × 0.5 rad/s", "±0.5 rad/s"]],
              caption="Action a(t) in [−1, 1]³ and its velocity command (`envs/go2_nav_2d.py: action_to_cmd`).",
              widths=[1.0, 2.0, 3.5])
    rep.table(["Reward term", "Value", "Typical size"],
              [["progress", "1.0 × decrease of the geodesic distance to the goal (m)", "≈ 0.03 per step at full speed"],
               ["time", "−0.005 per step", "0.005"], ["collision", "−10, episode ends (terminal)", "10"],
               ["arrival", "+10, episode ends (terminal)", "10"]],
              caption=f"Reward. The terms deliberately span three orders of magnitude (median |r| of the dense terms "
                      f"{st1['sim_prefill']['dense_reward_abs_median']} vs ±10 at the end; `training_data/stats.json`), "
                      f"the setting in which symlog and two-hot matter (section 7.2).", widths=[1.2, 3.4, 1.9])

    # ------------------------------------------------------------------------------------- 3. data
    rep.h1("3. Training data collection")
    rep.p("Each step of training data is a tuple (observation x(t), action a(t), reward r(t), is_first, is_last, "
          "is_terminal), stored one episode per `.npz` file in the replay format of `dreamer/replay.py`. The "
          "is_terminal flag marks arrival and collision, after which the value is not bootstrapped; is_last without "
          "is_terminal marks a time-out. The data README (`Q1_DreamerV3_WorldModel/training_data/README.md`) "
          "documents the schema, counts and plots.")
    rep.h2("3.1 Simulated dog data")
    rep.p("**The training environment** is a 2-D twin of the Go2: a 5 cm occupancy grid, the Go2's body as a "
          "0.70 × 0.31 m rectangle, 10 Hz with two integration sub-steps. Every reset draws a new world: 45 % rooms "
          "with random boxes and cylinders, 25 % corridors and 30 % one of three **training** MuJoCo houses "
          "rasterised from their models, plus random obstacles. The goal is placed 1.5–6 m away. Because the policy "
          "will be tested on a legged robot it never trained on, the twin's dynamics and sensors are randomised "
          "per episode (domain randomisation):")
    rep.table(["Randomised", "Range", "Why"],
              [["command → velocity lag", "0.08–0.30 s (first-order)", "the real gait controller lags the command"],
               ["velocity gain", "0.85–1.10", "the dog walks a little faster or slower than commanded"],
               ["command noise", "σ 0.03", "foot slip"], ["LiDAR noise", "σ 0–0.03 m", "sensor noise"],
               ["LiDAR ray dropout", "0–5 % of rays → max range", "dark or shiny surfaces"],
               ["velocity noise", "σ 0.02", "odometry noise"]],
              caption="Domain randomisation of the 2-D twin (Q1 README section 4.1).", widths=[1.8, 1.8, 2.9])
    sp, sr = st1["sim_prefill"], st1["sim_replay"]
    rep.p(f"**Random warm-up (prefill).** Before any network is used, {sp['steps']:,} steps in {sp['episodes']} "
          f"episodes ({sp['minutes']} min of simulated time) are collected with uniformly random actions "
          f"(`scripts/collect_prefill.py`). {sp['collisions']} of the {sp['episodes']} episodes end in a collision "
          f"and {sp['successes']} reaches the goal by chance, which is the point: the world model first sees bumps, "
          f"turns and wall hits from every direction.")
    rep.p(f"**Closed-loop collection.** After the warm-up the agent's own actor drives (with its exploration noise) "
          f"and every transition is appended to the replay buffer; after every 2 environment steps one training "
          f"update samples 16 sequences of 64 steps from the buffer. The main run (seed 0) collected "
          f"{sr['steps']:,} steps in {sr['episodes']} episodes ({sr['minutes']} min) this way, of which "
          f"{sr['successes']} reached the goal, {sr['collisions']} collided and {sr['time_limits']} timed out "
          f"(`training_data/sim_replay/`, a copy of main_s0's replay buffer). The data improves as the policy "
          f"improves: early episodes collide, later ones reach the goal.")
    fig(rep, Q1 / "training_data" / "plots" / "lidar_examples.png", "Four observations from the training data: "
        "the 36-sector LiDAR scan (m) and the goal (star), as the policy receives them "
        "(`training_data/plots/`).", 6.4)
    fig(rep, Q1 / "training_data" / "plots" / "trajectories.png", "Example trajectories of the collected "
        "simulator data (`training_data/plots/trajectories.png`).", 5.4)
    rep.h2("3.2 Real dog data")
    rep.p(f"In the lab session of 6 December 2026, {rt1['episodes']} drives on the real Go2 were recorded "
          f"({rt1['steps']:,} steps, {rt1['minutes']} min): three drives to the taped goal on each of the four test "
          f"courses (section 6) and 12 free drives around the obstacles. The operator drove from the laptop "
          f"keyboard; `real/record_teleop.py` logged the LiDAR map, odometry, the dog's measured velocity and the "
          f"command at 10 Hz, sensors only, and `real/convert_to_replay.py` converted the logs into exactly the "
          f"replay format above (same 36 sectors, same goal encoding, same reward), in "
          f"`training_data/real_teleop/`. 9 of the 12 goal drives ended within 0.35 m of the goal by odometry, "
          f"with no contacts.")
    rep.p("These episodes measure how well the world model trained in simulation predicts the real dog's sensors "
          "(section 5.4). One recording bug was found and fixed: over Wi-Fi the dog reports its velocity already in "
          "the body frame, and the recorder had rotated it a second time by the heading, so the logged actions were "
          "turned by up to 38° (two wander drives by about 170°). `real/fix_wifi_action_frame.py` undid the "
          "rotation (now within 3° of the odometry velocity in all 24 logs), the episodes were re-converted and the "
          "test re-run. The fix changed the open-loop errors by 1–4 %.")
    rep.table(["Data set", "Episodes", "Steps", "Minutes", "Use"],
              [["sim_prefill (random actions, 2-D twin)", sp["episodes"], f"{sp['steps']:,}", sp["minutes"], "world-model warm-up"],
               ["sim_replay (agent, 2-D twin, main_s0)", sr["episodes"], f"{sr['steps']:,}", sr["minutes"], "training"],
               ["real_teleop (keyboard, real Go2)", rt1["episodes"], f"{rt1['steps']:,}", rt1["minutes"], "world-model test on real data"]],
              caption="Question 1 training data (`training_data/stats.json`, `training_data/real_teleop/summary.json`).",
              widths=[2.6, 0.8, 0.8, 0.8, 1.6])

    # ------------------------------------------------------------------------------------- 4. implementation
    rep.h1("4. The DreamerV3 implementation")
    rep.p("DreamerV3 (Hafner et al., 2025) learns a model of the environment from replayed experience and trains "
          "its policy entirely on trajectories imagined by that model. The implementation here (`dreamer/`, about "
          "1,000 lines of PyTorch) follows the paper and the reference code danijar/dreamerv3, sized for a 4-core "
          "CPU. It is covered by unit tests (symlog / symexp, two-hot encoding, KL, action scaling, observation "
          "building, data conversion; 21 tests).")
    rep.h2("4.1 World model (RSSM)")
    rep.p("The recurrent state-space model keeps a deterministic state h(t) and a stochastic state z(t). Their "
          "concatenation s(t) = (h(t), z(t)) is the latent state from which everything is predicted:")
    rep.equation("Sequence model:  h(t) = GRU( h(t−1), z(t−1), a(t−1) )")
    rep.equation("Encoder (posterior):  z(t) ~ q( z(t) | h(t), x(t) )        Dynamics (prior):  ẑ(t) ~ p( ẑ(t) | h(t) )")
    rep.equation("Decoder:  x̂(t) ~ p( x(t) | s(t) )    Reward:  r̂(t) ~ p( r(t) | s(t) )    Continue:  ĉ(t) ~ p( c(t) | s(t) )")
    rep.table(["Part", "Implementation"],
              [["Encoder", "symlog(x) → MLP (2 × 128, LayerNorm, SiLU) → embedding"],
               ["Sequence model", "GRU, 256 units"],
               ["Posterior / prior", "32 categorical variables × 32 classes, 1 % uniform mix (unimix), straight-through gradients"],
               ["Decoder", "MLP → x̂(t); loss = squared error in symlog space"],
               ["Reward head", "two-hot over 255 bins spaced uniformly in symlog space on [−20, 20]; zero-initialised output layer"],
               ["Continue head", "Bernoulli, binary cross-entropy (c = 0 at a terminal step)"],
               ["KL terms", "L_dyn = 0.5 × max(1, KL[sg(q) ‖ p]),  L_rep = 0.1 × max(1, KL[q ‖ sg(p)]) (balancing + 1 nat free bits)"]],
              caption="World model (Q1 README section 5.1). sg = stop-gradient.", widths=[1.5, 5.0])
    rep.p("The world-model loss is the sum of the prediction losses (decoder, reward, continue) and the two KL "
          "terms, averaged over the 16 × 64 batch. The dynamics term trains the prior to predict the posterior; the "
          "smaller representation term keeps the posterior predictable; the free-bits floor of 1 nat stops the KL "
          "from collapsing the latent to nothing once it is small.")
    rep.h2("4.2 Actor-critic in imagination")
    rep.p("From 256 posterior states of the batch, the prior is rolled forward for H = 15 steps with actions from "
          "the actor. The critic v(s) and the actor π(a | s) are trained on these imagined trajectories only, "
          "never on real ones. The targets are λ-returns:")
    rep.equation("R(t) = r̂(t) + γ ĉ(t) [ (1 − λ) v(s(t+1)) + λ R(t+1) ],   R(H) = v(s(H)),   γ = 0.997, λ = 0.95")
    rep.equation("Actor loss = − sg( (R(t) − v(s(t))) / max(1, S) ) · log π(a(t) | s(t)) − η H[π(· | s(t))],   η = 3·10⁻⁴")
    rep.p("S is an exponential moving average of the 5th–95th percentile range of the returns (return "
          "normalisation): large returns are scaled down, small ones are not scaled up, so the actor's entropy "
          "bonus keeps the same meaning whatever the reward scale. The actor is a bounded normal distribution "
          "(tanh mean, σ in [0.1, 1]) trained with REINFORCE gradients as in the published DreamerV3; the critic "
          "is a two-hot head over the same 255 symlog bins, regularised towards a slow moving-average copy of "
          "itself. Optimisers: Adam with learning rate 1e-4 (world model) and 3e-5 (actor, critic), gradient "
          "clipping at 1,000 and 100.")
    rep.h2("4.3 Size, training schedule and compute")
    rep.table(["", "Paper (smallest size)", "Here", "Reason"],
              [["MLP units", "256", "128", "CPU: one update costs 0.44 s at this size vs 1.54 s at 256 units with 1,024 starts"],
               ["GRU / latent", "256 / 32 × 32", "256 / 32 × 32", "unchanged"],
               ["Imagination starts", "all 1,024", "256 random", "4 × cheaper actor-critic update"],
               ["Env steps", "10⁵–10⁷", "60k (main), 25k (ablations)", "compute budget"]],
              caption="What is smaller than the paper and why (`results/timing.json`).", widths=[1.3, 1.3, 1.4, 2.5])
    hz = T["horizon"]
    rep.table(["Imagination horizon H", "seconds per update", "extra RAM per update (MB)"],
              [[h, num(hz[h]["update_s"], 3), num(hz[h]["update_mem_mb"], 0)] for h in sorted(hz, key=int)],
              caption="Measured cost of one update vs horizon (2 threads, idle machine; `results/timing.json`).",
              widths=[1.8, 1.6, 2.2])
    rep.p("A random-action warm-up of 5,000 steps is followed by one update every 2 environment steps. Every "
          "5,000 steps the policy is evaluated on 30 fixed held-out episodes of the twin. Runs: three seeds of the "
          "main model for 60,000 steps (7.6 h each), and ablations for 25,000 steps with two seeds each (H = 200: "
          "one seed for 2,000 steps). The actor's learning rate was checked in three pilot runs: the paper's 3e-5 "
          "learned as fast as a 3 × larger one. A first pilot comparing actor-gradient estimators was invalidated "
          "by a bug (actions clipped before the REINFORCE log-probability) and discarded; it is documented in "
          "`results/invalid_actor_clip_bug/NOTE.md`.")

    # ------------------------------------------------------------------------------------- 5. sim results
    rep.h1("5. Results in simulation")
    rep.h2("5.1 Learning in the 2-D twin")
    m = S["main"]
    rep.table(["Seed", "env steps", "2-D success", "2-D collision", "2-D SPL", "wall time (h)"],
              [[s, f"{int(v['env_steps']):,}", pct(v["success"]), pct(v["collision"]), num(v["spl"]), num(v["wall_h"], 1)]
               for s, v in sorted(m["seeds"].items())],
              caption="Main runs at the last evaluation (30 fixed held-out 2-D episodes; `results/runs/main_s*/eval.csv`).",
              widths=[1.2, 1.0, 1.0, 1.0, 0.9, 1.0])
    fig(rep, P1 / "q1_main_learning_curves.png", "Learning curves of the three main seeds: success and collision "
        "rate on the 30 held-out 2-D episodes every 5,000 steps, and the training episode return (moving average). All three seeds pass 70 % success by 10,000 "
        "steps (1.5 h) and keep improving slowly to 60,000.", 6.4)
    fig(rep, P1 / "q1_main_world_model_losses.png", "World-model losses and actor entropy during training: the "
        "decoder and reward losses fall quickly; the dynamics KL rises from its free-bits floor to about 1.8 nats as "
        "the latent starts to carry information; the actor's entropy shrinks as it commits to a behaviour.", 6.4)
    rep.h2("5.2 Held-out MuJoCo Go2 (never trained on)")
    rep.p("The policy trained in the 2-D twin is tested, without any further training, on the full MuJoCo Go2 "
          "(legged locomotion, simulated LiDAR point cloud) through the same code path as the real dog, in three "
          "buildings never used in training (csi_office, csi_apartment, csi_warehouse), with 2–5 random obstacles "
          "added per episode. 60 episodes (20 per building), identical for every policy. Baselines: random actions, "
          "and the Phase 2 navigation stack (LiDAR occupancy grid, cost-field planner, pure pursuit and its safety "
          "layer), which builds its own map from the LiDAR as it goes.")
    rep.table(["Policy (60 episodes)", "success", "collision", "SPL", "time to goal (s)", "safety interventions / ep"],
              mujoco_rows(S, "mujoco"), caption="Standard held-out set (`results/eval_mujoco/<policy>.json`).",
              widths=[2.6, 0.7, 0.7, 0.6, 0.9, 1.0])
    fig(rep, P1 / "q1_mujoco_eval.png", "Held-out MuJoCo evaluation, standard set: success, collision rate and SPL "
        "per policy.", 6.4)
    rep.bullets([
        "**The policy transfers from the 2-D twin to the legged robot in unseen buildings with almost no loss** "
        "(seed 0: 100 % in the twin vs 98 % in MuJoCo on the same episodes). The MuJoCo episodes take about 20 % "
        "longer (10.3 s vs 8.5 s), because the real gait accelerates and turns more slowly than the twin.",
        "**It is as good as the hand-built Phase 2 stack on these episodes.** The planner never collides, but in 3 "
        "warehouse episodes (the three longest) it never moves: its planner reports \"no path\" on its inflated map. "
        "DreamerV3 needs no map and drives toward the goal bearing, around what it meets; it collides in 1–3 of 60.",
        "**Caveat:** the standard episodes are short (median shortest path 1.85 m), because start and goal must lie "
        "in the building's largest open region with 0.75 m clearance. The harder set below tests longer routes.",
    ])
    rep.h2("5.3 Harder held-out set: goals 4–10 m away")
    rep.p("The same three buildings, 20 new episodes each, with the start–goal distance drawn from 4–10 m (longer "
          "than any training goal) and 0.55 m clearance (narrower passages); median shortest path 4.39 m.")
    rep.table(["Policy (60 episodes)", "success", "collision", "SPL", "time to goal (s)", "safety interventions / ep"],
              mujoco_rows(S, "mujoco_hard"), caption="Harder held-out set (`scripts/evaluate.py --hard`, "
              "`results/eval_mujoco/*_hard.json`). 95 % interval on 90 % success with 60 episodes: about ±8 points.",
              widths=[2.6, 0.7, 0.7, 0.6, 0.9, 1.0])
    fig(rep, P1 / "q1_mujoco_eval_hard.png", "Harder held-out set (goals 4–10 m).", 6.4)
    rep.bullets([
        "**Longer goals separate the policies.** DreamerV3 drops from 95–100 % to 78–93 %; the planner drops to "
        "37 %: in 37 of its 38 failures the dog never moved.",
        "**The safety layer removes the collisions without losing success** for seed 0 (2 collisions → 0, success "
        "stays 93 %), but it changes outcomes both ways: two failures become successes and two successes become "
        "time-outs. On long routes it changes the command on a median of 61 control ticks per episode.",
        "**DreamerV3 failures of seed 0:** two office collisions and two time-outs (5.3 m and 2.3 m left).",
    ])
    fig(rep, FIG / "final_q1_mission_warehouse.png", "A DreamerV3 mission in the held-out warehouse (seed 0, "
        "standard set episode 8, 5.8 m path, 22.4 s): left of each frame the MuJoCo Go2, right the top-down map "
        "with the LiDAR rays and the path (`media/q1_mission_dreamer_csi_warehouse_ep8.mp4`).", 6.6)
    rep.h2("5.4 How good is the world model? Open-loop prediction")
    rep.p("To measure the model itself, it filters 10 real steps with the posterior and then imagines forward with "
          "the prior only, fed the actions that were really taken; its decoded LiDAR is compared with the real "
          "scan. Two baselines need no model: holding the last real scan, and the mean scan of the test set. The "
          "floor is the reconstruction error with every observation seen. The test set is 40 episodes in held-out "
          "2-D worlds (5,031 steps); the same test was run on the 24 real Go2 teleop episodes.")
    o_sim = load(Q1 / "results" / "openloop" / "main_s0_h50.json")
    o_real = load(Q1 / "results" / "openloop" / "main_s0_real_h50_h50.json")
    ks = [1, 10, 25, 50]
    rows = []
    for lab, o in (("2-D twin test episodes", o_sim), ("real Go2 teleop episodes", o_real)):
        rows.append([f"world model, {lab}", *[num(o["lidar_mae_m"][k - 1], 3) for k in ks], num(o["posterior_recon_lidar_mae_m"], 3)])
        rows.append([f"hold the last scan, {lab}", *[num(o["baseline_hold_last_lidar_mae_m"][k - 1], 3) for k in ks], ""])
        rows.append([f"mean scan, {lab}", *[num(o["baseline_mean_scan_lidar_mae_m"][k - 1], 3) for k in ks], ""])
    rep.table(["LiDAR mean abs error (m)", "step 1", "step 10", "step 25", "step 50", "reconstruction"], rows,
              caption="Open-loop LiDAR error of main_s0 (`results/openloop/main_s0_h50.json`, "
                      "`main_s0_real_h50_h50.json`).", widths=[2.6, 0.7, 0.7, 0.7, 0.7, 1.0])
    fig(rep, FIG / "final_q1_openloop_sim_real.png", "Open-loop LiDAR prediction error vs imagined steps, in the "
        "twin's held-out worlds and on the real dog's teleop drives, against holding the last real scan.", 6.2)
    fig(rep, P1 / "q1_dream_vs_real_sim_frames.png", "Dream vs reality: real LiDAR (left), the world model's "
        "imagination of it (middle) and both overlaid (right), 1, 10 and 48 steps after the last real "
        "observation (`media/q1_dream_vs_real_sim.mp4`).", 5.6)
    rep.bullets([
        "**The decoder is coarse:** even with every observation seen it is off by 0.23 m per sector (0.35 m on real "
        "data). It keeps the room's shape but not sharp corners or thin openings.",
        "**The error compounds:** about 0.46 m after 1 s and about 1 m after 5 s, worse than holding the last scan at "
        "every horizon. The real dog moves slowly (≤ 0.3 m/s), so holding the scan is an especially strong baseline.",
        "**A model trained only in the 2-D twin predicts the real dog's LiDAR nearly as well as the twin's own**: "
        "about 20 % worse at short range and slightly better at 50 steps. The higher reconstruction floor on real "
        "data (0.35 m vs 0.23 m) shows that the real Wi-Fi LiDAR (an accumulated voxel map with the floor removed) "
        "looks different from the twin's ray cast even when the decoder sees every scan.",
        "**This is good enough for control:** the actor only trains on 15-step rollouts, where the error is "
        "0.25–0.55 m, and the reward and value heads need only \"closer, farther, about to hit something\".",
    ])

    # ------------------------------------------------------------------------------------- 6. real
    rep.h1("6. Results on the real Go2")
    rep.h2("6.1 Setup and course")
    rep.p("One lab session (6 December 2026), one operator, one room; the dog reached over Wi-Fi (WebRTC). The "
          "actor of main_s0, trained only in the 2-D twin, drove the dog through `real/deploy.py --link wifi`; "
          "Phase 2's safety layer filtered every command; every step was logged to `results/deploy/<run>/log.jsonl`. "
          "Course: a start cross S and one tape goal mark 3.0 m straight ahead; the four goals differ by obstacles: "
          "**G1** none, **G2** one box on the line at 1.5 m, **G3** two boxes forming a gap of about 1 m, **G4** a "
          "chair and a bin. Success: the dog stops with its centre within **0.35 m of the mark, measured with a "
          "tape** (odometry drifts).")
    rows = {r["run"]: r for r in csv.DictReader(open(Q1 / "real" / "lab_sheet_s1.csv"))}
    goals = {"G1": "G1, no obstacles", "G2": "G2, box on the line", "G3": "G3, ~1 m gap", "G4": "G4, chair + bin"}
    trows, tot = [], [0, 0, 0]
    for g, lab in goals.items():
        rs = [r for r in Q1_COUNTED if r.startswith(g)]
        summ = [load(Q1 / "results" / "deploy" / r / "summary.json") for r in rs]
        arr = sum(s["result"] == "arrived" for s in summ)
        tape = [float(rows[r]["tape_dist_to_goal_m"]) for r in rs]
        ok = sum(t <= 0.35 for t in tape)
        secs = [s["seconds"] for s in summ if s["result"] == "arrived"]
        trows.append([lab, len(rs), f"{arr}/{len(rs)}", f"**{ok}/{len(rs)}**", ", ".join(f"{t:.2f}" for t in tape),
                      f"{min(secs):.0f}–{max(secs):.0f}", sum(rows[r]["contact(y/n)"].strip() == "y" for r in rs)])
        tot = [tot[0] + len(rs), tot[1] + arr, tot[2] + ok]
    trows.append(["**Total**", tot[0], f"**{tot[1]}/{tot[0]}**", f"**{tot[2]}/{tot[0]}**", "", "", 0])
    rep.table(["Goal", "runs", "arrived (odometry)", "within 0.35 m (tape)", "tape distance (m)", "time to arrive (s)", "contacts"],
              trows, caption="DreamerV3 on the real Go2, counted runs (`real/lab_sheet_s1.csv`, "
              "`results/deploy/<run>/summary.json`). No operator take-over in any counted run.",
              widths=[1.4, 0.5, 0.9, 0.9, 1.6, 0.8, 0.6])
    fig(rep, Q1 / "media" / "q1_real_runs.png", "The 16 counted real runs, top-down from the dog's odometry (S at "
        "the origin, x forward; grid 0.5 m). Circle: the 0.35 m success radius around the taped mark. Red dots: "
        "steps where the safety layer changed the command. In G2 and G4 the paths bend left round the obstacles.", 4.6)
    fig(rep, FIG / "final_q1_real_tape.png", "Per run: final distance to the mark by tape, run time and the share "
        "of steps the safety layer changed. G3 #1 is the one failure (stopped 1.0 m short, turned in place to the "
        "60 s limit); G1 #2 arrived by odometry but was 0.37 m from the mark by tape.", 6.6)
    fig(rep, FIG / "final_q1_dogcam_G2.png", "Run G2 #8 from the dog's own front camera, with the step's numbers on "
        "each frame (goal distance and bearing, the command; SAFETY when the safety layer changed it): the box on "
        "the line, the dog steps left round it and walks on to the mark (tape 0.05 m; "
        "`media/q1_real_dogcam_G2_try8.mp4`).", 6.6)
    rep.bullets([
        "**15 of 16 runs arrived by odometry and 14 of 16 within 0.35 m by tape**, with no contact and no "
        "take-over. The policy, trained only in a 2-D simulator, transfers to the real dog.",
        "**The safety layer shaped the paths round obstacles:** it changed the command on 41–78 % of steps in G2 and "
        "G4, 5–31 % in the successful G3 runs and 0–14 % in G1. The results are therefore those of actor + safety "
        "layer, the same combination as the \"with safety layer\" rows in simulation.",
        "**G3 #1 failed:** the gap was laid about 0.2 m right of the line with an object in its middle; the safety "
        "layer stopped the dog 0.6 m short, and the actor never reverses (its forward command range is 0–0.3 m/s), "
        "so it turned in place until the 60 s limit. With the gap re-centred: 4/4.",
        "**Excluded runs are kept and documented** (`results/deploy/NOTES.md`): a person standing in front of the dog, "
        "two runs where the dog never stood up (a stand-up bug), and seven runs sent to the checklist's default goal "
        "offsets instead of the taped mark or run before the floor fix below.",
    ])
    rep.h2("6.2 What had to be fixed on the real dog")
    rep.bullets([
        "**Stand-up.** The teleop library allows only a few actions, so the stand request failed and the dog stayed "
        "locked; now StopMove → StandUp → BalanceStand with waits.",
        "**One-sided avoidance.** The raw actor always went right round obstacles, a bias learned in the twin. The "
        "deployed policy averages the actor with its left-right mirror image (mirrored LiDAR sectors, goal bearing, "
        "velocity and previous action, output flipped back). In a MuJoCo check it still reached 10/10 goals, with "
        "left and right choices balanced.",
        "**Floor in the LiDAR map.** The Wi-Fi voxel map includes the floor (up to about 8 cm) and points above the "
        "dog, which the safety layer read as obstacles; only points 0.10–0.60 m above the floor are kept now.",
        "**Goal positions.** The session helper first used the checklist's default goal offsets, not the single "
        "taped mark; all goals are now (3.0 m, 0.0 m).",
    ])
    rep.p("**Limits seen on the real dog:** no reverse, so an obstacle close in front can trap the dog; objects "
          "lower than 10 cm are invisible in the Wi-Fi map; and 16 runs to one goal distance in one room show that "
          "the policy transfers, but do not measure its success rate precisely.")

    # ------------------------------------------------------------------------------------- 7. questions
    rep.h1("7. Answers to the three questions")
    rep.p("Each answer gives the reasoning and then the measurement from an ablation run in the same setting "
          "(25,000 environment steps, 2–3 seeds, evaluated on the same 30 held-out 2-D episodes).")
    rep.h2("7.1 Why does the world model use a deterministic recurrent state h(t) together with a discrete "
           "categorical state z(t), rather than a single Gaussian latent vector?")
    rep.p("**Two jobs, two kinds of state.** The latent state has to (a) remember what the dog has seen over many "
          "steps and (b) represent what is uncertain about the next step. h(t) is the output of a GRU: a "
          "deterministic memory whose gradient flows stably through time, so information such as \"there was a "
          "wall on the left two seconds ago\" survives even after the wall leaves the LiDAR's view as the dog turns. "
          "A sampled stochastic variable cannot do this reliably: information that has to pass through a random "
          "sample at every step is corrupted by the sampling noise, and its gradient through many sampling steps "
          "is noisy.")
    rep.p("**Why categorical, not Gaussian.** z(t) holds the step-to-step uncertainty. As 32 categorical "
          "variables with 32 classes each, it can represent several distinct possible futures at once (a gap that "
          "opens on the left or on the right) instead of averaging them into one blurred prediction, which is what "
          "a single unimodal Gaussian does. The KL between categoricals is bounded and well-behaved, which makes it "
          "easy to balance against the reconstruction loss with the dynamics / representation split and free bits; "
          "with a Gaussian, the KL is unbounded, the posterior variance can shrink toward zero, and the KL term "
          "competes with reconstruction, so the model either collapses the posterior onto the prior or ignores the "
          "prior. Straight-through gradients make the discrete sample trainable, and the 1 % uniform mix keeps every "
          "class reachable.")
    rep.table(["Latent variant (25k steps)", "seeds", "2-D success (per seed)", "decoder loss", "KL dyn (nats)", "s / update"],
              [["h (GRU) + 32 × 32 categorical z (DreamerV3)", 3, "82 % (87, 83, 77)", "0.56–0.58", "1.8", "0.89"],
               ["one diagonal Gaussian z, no h", 2, "38 % (0, 77)", "1.34–1.35", "8.1–8.6", "0.36"],
               ["32 × 32 categorical z, no h", 2, "48 % (30, 67)", "1.28–1.30", "2.6–2.8", "0.83"]],
              caption="Latent ablation (`results/runs/{main,gauss,cat_noh}_s*/`; Q1 README section 8.1). s / update "
                      "measured during training with 3 runs sharing the CPU.", widths=[2.4, 0.5, 1.3, 0.8, 0.9, 0.7])
    fig(rep, P1 / "q1_ablation_latent.png", "Latent ablation over training: 2-D success, decoder loss and KL for "
        "the three latent designs.", 6.4)
    fig(rep, P1 / "q1_ablation_latent_success.png", "Latent ablation: success after 25,000 steps; dots are seeds.", 4.4)
    rep.p("**Measured.** Only the DreamerV3 latent learns reliably in the budget. Without h, the decoder loss is "
          "more than twice as high: one LiDAR scan does not show what is behind the dog or how fast it turns, and "
          "without a recurrent state that history is lost. The single Gaussian is the least stable: its KL is 4–5 × "
          "the categorical one and one seed never learned to drive (0 %, mostly time-outs) while the other reached "
          "77 %. Open loop, the Gaussian model predicts a blurred, nearly constant scan (0.46 m error at step 1, "
          "barely below its 0.44 m reconstruction floor), while the categorical model is sharp (0.26 m) but "
          "compounds error. The price of the DreamerV3 latent is 2.5 × the update time of the Gaussian model; at "
          "equal environment steps it is the only variant that learns reliably.")

    rep.h2("7.2 How do symlog predictions and two-hot binned rewards and values prevent gradient explosions?")
    rep.p("**The problem.** With a squared-error loss L = ½(y − ŷ)², the gradient with respect to the prediction is "
          "(ŷ − y): it grows linearly with the size of the target. Rewards and returns differ by orders of "
          "magnitude between tasks and, within one task, between steps (here ±10 at arrival or collision vs about "
          "0.03 per step), so the gradients of the reward head, the critic and the decoder, and through them the "
          "world model's shared layers, are dominated by the rare large targets and can explode when the reward "
          "scale changes. Clipping then decides the update instead of the loss.")
    rep.equation("symlog(x) = sign(x) · ln(1 + |x|)          symexp(x) = sign(x) · (e^|x| − 1)")
    rep.p("**Symlog** compresses large magnitudes logarithmically but is close to the identity near zero, so small "
          "values keep their resolution. The encoder input and the decoder's targets live in symlog space: a target "
          "100 times larger is only about 4.6 units larger after symlog, so its squared-error gradient grows by a "
          "few units, not by a factor of 100.")
    rep.p("**Two-hot** turns the regression of rewards and values into classification. 255 bins b(1…255) are spaced "
          "uniformly in symlog space; a target y is written as weights on the two neighbouring bins (two-hot), so "
          "that the weighted bin values sum to symlog(y). The head outputs a softmax p over the bins and is trained "
          "with cross-entropy; the prediction is symexp(Σ p(i) b(i)). The gradient of cross-entropy with respect to "
          "each logit is p(i) − target(i), a difference of two probabilities, **always between −1 and 1, whatever the "
          "size of the reward**. Large and small rewards therefore produce gradients of the same size, and the "
          "distribution can also represent several possible returns. Return normalisation (section 4.2) protects the "
          "actor in the same way.")
    rep.table(["Variant (25k steps)", "2-D success (per seed)", "median grad norm, world model / critic", "largest grad norm",
               "updates over the clip (WM / critic)"],
              [["symlog + two-hot (DreamerV3)", "82 % (87, 83, 77)", "5.3 / 1.9", "92 / 10", "0 % / 0 %"],
               ["two-hot, rewards × 100", "72 % (73, 70)", "5.6 / 3.2", "92 / 10", "0 % / 0 %"],
               ["plain MSE, no symlog", "32 % (37, 27)", "18.6 / 3.7", "178 / 31", "0 % / 0 %"],
               ["plain MSE, rewards × 100", "28 % (27, 30)", "1,689 / 173", "323,251 / 2,342", "59 % / 87 %"]],
              caption="Symlog / two-hot ablation (seed 0 gradient statistics from `results/runs/<run>/grads.csv`; Q1 "
                      "README section 8.2). Clip thresholds: 1,000 (world model), 100 (critic).",
              widths=[1.8, 1.2, 1.5, 1.2, 1.2])
    fig(rep, P1 / "q1_ablation_symlog_grads.png", "Gradient norms during training: world model, critic and actor, "
        "and the critic loss, for the four variants (log scale).", 6.4)
    fig(rep, P1 / "q1_ablation_symlog_success.png", "Symlog / two-hot ablation: success after 25,000 steps; dots are "
        "seeds.", 4.6)
    rep.p("**Measured.** With symlog and two-hot, multiplying every reward by 100 leaves the world model's "
          "gradient norms unchanged (median 5.3 → 5.6, the same maximum) and success within seed noise (82 % → "
          "72 %): one set of hyperparameters works for any reward scale, which is DreamerV3's claim. With plain "
          "MSE the scale leaks into the gradients: 3.5 × larger at the normal scale and about 320 × larger at × 100 "
          "(largest norm 323,251); more than half of the world-model updates and nearly all critic updates then "
          "hit the clipping threshold. MSE also learns worse at the normal scale (32 % vs 82 %), because squared "
          "error on raw values is dominated by the rare ±10 rewards. The actor's gradient is the same in all four "
          "variants (median 0.13–0.22): return normalisation protects it; what breaks without symlog and two-hot "
          "is the world model and the critic the actor relies on.")

    rep.h2("7.3 Why is the actor-critic trained on a short imagined rollout (H = 15) and not on whole episodes "
           "of 1,000 steps?")
    rep.p("**Model error compounds.** Each imagined step feeds the model's own prediction back in, so errors "
          "accumulate: measured on held-out episodes, the imagined LiDAR is 0.26 m off one step ahead and about 1 m "
          "off fifty steps ahead (section 5.4), and it levels off around 1.1–1.2 m by 200 steps, worse than a mean "
          "scan. Returns computed over hundreds of imagined steps would train the actor on fiction and invite it to "
          "exploit the model's errors.")
    rep.p("**The critic carries the long term.** The λ-return bootstraps from the critic's value at the end of the "
          "rollout, R(H) = v(s(H)), so the actor still optimises the long-term, discounted return (γ = 0.997, an "
          "effective horizon of hundreds of steps) while the rollout only has to be accurate locally. Late steps "
          "also contribute little: with λ = 0.95 the weight of step k is about 0.95^k (0.95^50 ≈ 0.08).")
    rep.p("**Cost and gradient quality.** Imagination is sequential, every step passes through the GRU, the prior "
          "and the actor, and back-propagation stores all of them: time and memory grow with H. Rollouts also start "
          "from 256 replayed states, so short rollouts from many starts cover the state space better than a few "
          "long rollouts, and the actor's gradient signal is diluted over long chains.")
    rows = []
    hm = S["horizon"]["table"]
    for k, lab in (("h5", "5"), ("main", "15 (DreamerV3)"), ("h50", "50")):
        v = hm[k]
        rows.append([lab, f"{pct(v['success'])} ({', '.join(f'{100 * x:.0f}' for x in v['success_per_seed'])})",
                     pct(v["collision"]), num(v["spl"])])
    rows.append(["200", "0 % after 2,000 steps (1 seed; cost only)", "–", "–"])
    for r, h in zip(rows, ("5", "15", "50", "200")):
        r += [num(hz[h]["update_s"], 2), f"{hz[h]['update_mem_mb']:.0f} MB"]
    rep.table(["H", "2-D success at 25k (per seed)", "collision", "SPL", "s / update (idle CPU)", "extra RAM / update"],
              rows, caption="Imagination horizon sweep (`results/summary.json` → horizon; Q1 README section 8.3).",
              widths=[1.1, 2.0, 0.8, 0.6, 1.1, 1.0])
    fig(rep, P1 / "q1_ablation_horizon.png", "Horizon sweep. Left: success at 25,000 steps vs H (dots are seeds; "
        "the cross is H = 200 after only 2,000 steps). Middle: cost per update. Right: the world model's open-loop "
        "LiDAR error vs imagined steps, with the horizons marked.", 6.6)
    rep.p("**Measured.** Mean success rises from 78 % (H = 5) to 82 % (H = 15) and 90 % (H = 50, both seeds). With H = "
          "5 (0.5 s) the actor sees collisions and arrival only through the critic's bootstrap. H = 50 learned "
          "fastest early and matched the 60,000-step result of the main runs, at twice the cost per update; with 30 "
          "evaluation episodes per seed, the step from 15 to 50 is a trend rather than a resolved difference. "
          "H = 200 costs 10.7 s and 1 GB per update, 23 × the H = 15 cost, so it could only run 2,000 steps (its 0 % "
          "there measures nothing about quality: at 2,000 steps every run still has its initial actor entropy). A "
          "1,000-step rollout would be worse on all three counts: model error well past the point where the "
          "imagined scan is worse than a mean scan, a cost of at least about 54 s per update (5 × the measured "
          "H = 200 cost if it only grew linearly; it grew faster than that from H = 50 to 200), over 100 × the "
          "H = 15 cost, and a weaker gradient. **Conclusion:** the useful horizon is long enough for the events "
          "that matter (an obstacle, the goal) to appear inside the rollout, 1.5–5 s at walking speed here, and no "
          "longer; the critic handles the rest.")

    # ------------------------------------------------------------------------------------- 8, 9
    rep.h1("8. Discussion (Question 1)")
    rep.bullets([
        "**What worked.** A world-model agent trained only in a cheap, domain-randomised 2-D twin transferred to the "
        "legged MuJoCo robot in unseen buildings and to the real Go2 (14/16), with the safety layer as a backstop. "
        "On long routes it beat the map-based Phase 2 stack (93 % vs 37 %), because it needs no map.",
        "**Each DreamerV3 design choice the question asks about mattered at this scale**, and the ablations "
        "measured why: memory and multimodality (7.1), scale-invariant gradients (7.2), and a horizon that trades "
        "foresight against model error and cost (7.3).",
        "**Limitations.** Two or three seeds per condition and 30 evaluation episodes in 2-D (±15 points at 80 %); "
        "a model smaller than the paper's and trained for far fewer steps; a world model worse than holding the "
        "last scan as a long-horizon predictor; the twin's domain randomisation was not ablated; the safety layer is "
        "not a guarantee (it missed one simulated collision and caused two time-outs); the real test is 16 runs in "
        "one room.",
        "**Next.** Fine-tune the world model on the real teleop data, train at the paper's size on a GPU with five "
        "seeds per ablation, add a reverse action so the dog can back out of dead ends, and test more rooms and "
        "goal distances on the real dog.",
    ])
    rep.h1("9. Deliveries (Question 1)")
    rep.table(["Item", "Where (folder Final_Exam/Q1_DreamerV3_WorldModel/)"],
              [["Collected training data", "training_data/: sim_prefill, sim_replay, real_teleop (24 real drives, raw logs and converted), "
                "floor_maps, README.md and stats.json"],
               ["Training code", "dreamer/ (RSSM, networks, distributions, agent, replay), scripts/train.py, envs/, scripts/ablations.py"],
               ["Evaluation code", "scripts/evaluate.py (MuJoCo), scripts/openloop.py, real/deploy.py, real/record_teleop.py"],
               ["Detailed README", "README.md (13 numbered sections)"],
               ["Word report", "this document; also report/Q1_report.docx"],
               ["Videos", "media/: missions in the three held-out buildings, the planner failing, training progress, dream vs "
                "reality, the four real courses and three runs from the dog's own camera (media/YOUTUBE.md). "
                "**All real Go2 runs on YouTube: https://youtu.be/GXwyqaWj-8w**"],
               ["Tests", "tests/ (21 pytest tests)"]],
              caption="Question 1 deliveries.", widths=[1.6, 4.9])

    # =========================================================================================== PART II
    rep.page_break()
    rep.h1("Part II. Question 2: A vision-language-action model for instructed navigation")
    rep.h1("10. Task and design")
    rep.p("**Task: language-instructed object navigation.** The dog is given an instruction such as \"go to the "
          "red box\" or \"please approach the black backpack\" and must walk to that object and stop in front of it, "
          "among several objects of which some share its colour or its type. This is the navigation use of a VLA "
          "presented in class, made practical for the Go2: it uses the same front camera and velocity interface as "
          "the real dog, success can be measured with a tape, and it is a clean test of whether the model reads the "
          "language (the same scene with a different instruction must lead to a different goal).")
    rep.table(["Item", "Choice"],
              [["Input", "front camera RGB (320 × 240), state (measured velocity + previous command, 6 numbers), the instruction"],
               ["Output", "velocity command (vx, vy, wz) at 10 Hz, clamped to vx −0.1…0.3 m/s, vy ±0.15 m/s, wz ±0.5 rad/s"],
               ["Objects (simulator)", "boxes (red, blue, green, yellow), chairs (black, brown, blue), an orange cone, trash cans (grey, black, green)"],
               ["Objects (real lab)", "a red box (red drawer unit on a cabinet), a black backpack, a blue bin, a vacuum"],
               ["Success", "stops with its centre ≤ 0.75 m from the target's edge, facing it (target is the closest object within ±35° of the heading); "
                "on the real dog: nose within 0.75 m of the instructed object, by tape"],
               ["Episode end", "the policy holds still for 1 s, a collision, or the time limit (40–60 s)"]],
              caption="Question 2 task definition (Q2 README section 1).", widths=[1.4, 5.1])
    rep.p("**Design: a two-level system, as in NaVILA.** NaVILA (Cheng et al., 2024) runs a VLA at a low rate to "
          "produce mid-level actions and lets a separate locomotion policy walk. The Go2 already has that low level, "
          "its built-in velocity controller, so here the VLA is the high level: it outputs body-velocity commands. "
          "It predicts a chunk of 50 commands (5 s), of which 10 are executed before it re-plans (receding horizon), "
          "so a wrong first guess is corrected within a second. Phase 2's LiDAR safety layer is outside the learned "
          "model and has the last word: the VLA chooses where to go, the geometric layer guarantees not to hit.")
    fig(rep, FIG / "final_q2_pipeline.png", "Question 2 system. Top: demonstrations from the simulator and the real dog "
        "are converted to a LeRobot dataset and used to fine-tune SmolVLA. Bottom: closed loop at 10 Hz; on the real "
        "dog an open-vocabulary detector grounds the named object (section 15.3), and the safety layer filters every "
        "command.", 6.4)

    rep.h1("11. The VLA model")
    rep.p("**SmolVLA** (`lerobot/smolvla_base`, Shukor et al., 2025) is a 450 M-parameter vision-language-action "
          "model. It combines the SmolVLM2 vision-language backbone (cut to 16 layers) with a 100 M-parameter action "
          "expert, a transformer that generates a chunk of 50 continuous actions by **flow matching**: starting from "
          "noise, it integrates a learned velocity field in 10 steps, conditioned on the backbone's features of the "
          "image, the instruction and the state. It was chosen because (1) it is pretrained on robot data; (2) it "
          "fits and fine-tunes on the lab's 12 GB GPU, where larger VLAs such as OpenVLA (7 B) do not; (3) its "
          "continuous action output maps directly to the Go2's velocity command, with no action tokenisation; and "
          "(4) LeRobot provides the dataset format and training loop.")
    rep.table(["Item", "Value"],
              [["Base model", "lerobot/smolvla_base, 450 M parameters"],
               ["Trained", "the action expert and its input/output projections, 99.9 M of 450 M parameters (vision encoder and "
                "language model frozen: SmolVLA's defaults)"],
               ["Inputs", "camera → resized with padding to 512 × 512; state padded to 32; instruction tokenised (≤ 48 tokens)"],
               ["Output", "chunk of 50 actions, flow matching with 10 denoising steps; the first 3 dimensions are (vx, vy, wz)"],
               ["Normalisation", "state and action: mean / std of the training set"],
               ["Optimiser", "AdamW (β 0.9 / 0.95), LR 1e-4, gradient clip 10, cosine decay with warm-up (SmolVLA preset)"],
               ["Software", "LeRobot 0.7.0, transformers 5.22, torch 2.15"]],
              caption="Model and fine-tuning settings (Q2 README section 4).", widths=[1.4, 5.1])

    rep.h1("12. Training data collection")
    rep.h2("12.1 Simulated demonstrations")
    rep.p("**The expert** is Phase 2's navigation stack given the target's **true** position: an occupancy grid "
          "seeded with the building's map, a cost-field planner, pure pursuit and the safety layer. It walks to the "
          "closest free point 0.55 m from the target's edge, turns to face it, creeps to 0.60 m and holds still for "
          "0.8 s. The VLA never sees the target position; it must find the object from pixels and words. While the "
          "expert drives the MuJoCo Go2, `scripts/collect_sim_demos.py` records the front camera, the state, the "
          "command and the instruction at 10 Hz.")
    rep.p("**Domain randomisation per episode:** the building; 3–5 objects at random free places (at least 1.2 m "
          "apart, scale ±10 %, random yaw); object colour jitter (±12 % per channel); an extra light with random "
          "direction and brightness; a random start 2–7 m from the target, sometimes facing away (\"turn around and "
          "…\" instructions). **Instructions** come from templates (\"go to the {colour} {object}\", \"head to the "
          "{object} that is {colour}\", …); a separate set of phrasings is held out for testing (\"please approach "
          "the …\", \"make your way to the …\").")
    srows = []
    for sp_, lab, use in (("train", "train", "fine-tuning"), ("val", "val", "checkpoint choice"),
                          ("test_place", "test_place", "new object placements"),
                          ("test_phrase", "test_phrase", "held-out phrasings"),
                          ("test_scene", "test_scene", "held-out buildings")):
        v = st2[sp_]
        srows.append([lab, v["episodes"], f"{v['frames']:,}", f"{100 * v['expert_success_rate']:.0f} %"
                      if "expert_success_rate" in v else f"{v['expert_success']}/{v['episodes']}", use])
    rep.table(["Split", "episodes", "frames (10 Hz)", "expert success", "use"], srows,
              caption="Simulator demonstrations (`training_data/stats.json`). The LeRobot training set keeps the 286 "
                      "successful, collision-free training demos (48,118 frames).", widths=[1.2, 0.8, 1.1, 1.0, 2.4])
    fig(rep, Q2 / "training_data" / "plots" / "example_frames.png", "Example simulator training frames with their "
        "instructions: what SmolVLA sees (`training_data/plots/`).", 6.2)
    fig(rep, FIG / "final_q2_expert.png", "Two expert demonstrations: front camera (left of each frame) and top-down "
        "map (right; target ringed, the expert's path in blue). The expert stops in front of the named object, "
        "facing it (`media/expert_demos.mp4`).", 6.6)
    rep.p("**The expert is not perfect on the held-out buildings.** All 12 of its test_scene failures are in one "
          "house (scenesmith_house_186); re-running it with its verbose log showed that in 10 of them its planner "
          "reports \"no path\" (its inflated grid closes a passage), the same planner symptom as in Question 1.")
    rep.h2("12.2 Real demonstrations")
    rep.p("In the lab, 46 demonstrations were driven on the real Go2 from the laptop keyboard and recorded with "
          "`real/record_demos.py` (sensors only, over Wi-Fi): front camera at 320 × 240, state, command and "
          "instruction at 10 Hz, 13,849 frames (23 min), 11 distinct instructions, in layout L2 with the four lab "
          "objects (red box 12, black backpack 11, blue bin 9, vacuum 14 demonstrations). 35 are used for training "
          "and 11 held out for testing; 42 of the 46 reached their target by the operator's verdict. The same "
          "action-frame bug as in Question 1 (the dog's body-frame velocity rotated a second time) was found after "
          "the first real fine-tune and corrected exactly in all 46 demos (they now agree with the odometry within "
          "0–2°).")
    rep.p("**Conversion** (`scripts/to_lerobot.py`): successful, collision-free episodes → LeRobotDataset v3.0 "
          "with the features observation.images.front (video), observation.state (6), action (3) and task (the "
          "instruction), 10 fps; video files are capped at 40 MB to stay within GitHub's limit.")

    rep.h1("13. Training")
    rep.table(["Model", "Data", "Steps (batch)", "Hardware, time", "Final loss"],
              [["sim_only_cpu → cpu2", "simulator", "500 + 1,000 (8)", "4-core CPU, 9.1 h", "0.322"],
               ["sim_only_gpu", "simulator", "20,000 (32)", "RTX 4000 Ada, 5.6 h", "0.085"],
               ["sim_real_v2_gpu", "simulator + real_train × 3 (action frame fixed)", "4,000 from sim_only_gpu (32)", "GPU, 67 min", "0.547"],
               ["sim_real_v3_gpu", "real_train, vacuum relabelled \"black vacuum\"", "1,000 from v2 (32)", "GPU, 17 min", "0.728"]],
              caption="Fine-tuning runs (`results/train/<run>/done.json`; code `scripts/train_smolvla.py`, which wraps "
                      "lerobot-train and logs loss, gradient norm and step time).", widths=[1.4, 2.2, 1.3, 1.1, 0.6])
    fig(rep, FIG / "final_q2_train_loss.png", "Flow-matching training loss. Left: the CPU fine-tune (500 + 1,000 steps "
        "at batch 8). Right: the GPU fine-tunes, cumulative steps; the loss jumps when real demonstrations are added "
        "(sim_real_v2) and again when only real data is used (v3), because the real images are new to the model.", 6.6)
    rep.p("**Compute.** On the 4-core CPU one training step costs 13–24 s (batch 4–8) and one chunk prediction about "
          "5 s (`results/train/timing_cpu.json`), so a single pass over the 48,118 training frames would take about "
          "40 h; the CPU runs (12,000 samples, 25 % of one pass) are a test of the pipeline. On the GPU a chunk takes "
          "about 175 ms, fast enough for the real dog.")

    rep.h1("14. Results in simulation")
    rep.p("The 1,500-step CPU model was evaluated closed loop in MuJoCo, through the real dog's code path with the "
          "safety layer on, on the same episode specifications as the expert's demonstrations (identical scenes, "
          "objects and starts), with a 40 s limit. Controls: the same model with a **blank** instruction and with a "
          "**shuffled** one (another episode's instruction, usually naming a different object).")
    E = Q2 / "results" / "eval"
    erows = []
    for tag, lab in (("expert_test_place", "expert, test_place"), ("expert_test_phrase", "expert, test_phrase"),
                     ("expert_test_scene", "expert, test_scene"), ("sim2_train", "SmolVLA, train (memorisation check)"),
                     ("sim2_test_place", "SmolVLA, test_place"), ("sim2_test_phrase", "SmolVLA, test_phrase"),
                     ("sim2_test_scene", "SmolVLA, test_scene (held-out buildings)"),
                     ("sim2_blank_test_scene", "SmolVLA, test_scene, blank instruction"),
                     ("sim2_shuffled_test_scene", "SmolVLA, test_scene, shuffled instruction")):
        s = load(E / f"{tag}.json")["summary"]
        erows.append([lab, s["episodes"], pct(s["success"]), pct(s["wrong_object"]), pct(s["collision"]),
                      num(s["target_edge_m"]), num(s["interventions"], 0) if s.get("interventions") is not None else "–"])
    rep.table(["Policy / split", "episodes", "success", "wrong object", "collision", "final distance to target (m)",
               "safety interventions / ep"], erows,
              caption="Closed-loop simulator results, SmolVLA after 1,500 CPU steps (`results/eval/<tag>.json`).",
              widths=[2.2, 0.8, 0.6, 0.6, 0.6, 0.9, 0.9])
    fig(rep, FIG / "final_q2_sim_results.png", "Success in simulation: the expert (which knows the target's position) "
        "against SmolVLA after the short CPU fine-tune. The expert's test_scene ceiling is 60 % (planner \"no path\" "
        "in one house); SmolVLA was evaluated on the first 20 test_scene episodes.", 6.2)
    fig(rep, FIG / "final_q2_vla_sim.png", "SmolVLA (CPU fine-tune) in a held-out building, \"walk to the green trash "
        "can\": the dog walks and turns but does not find the can and runs to the time limit, 3.18 m short "
        "(`media/vla_test_scene.mp4`).", 6.6)
    rep.bullets([
        "**2 successes in 70 episodes**, both just inside the 0.75 m threshold, and neither stopped on its own: all "
        "70 episodes ran to the time limit. Re-running one success alone (different flow-matching noise) failed: "
        "the dog ended 0.32 m from the black chair but facing the blue chair.",
        "**No collisions in 70 episodes despite a poor policy:** the safety layer changed the command on about 70 % "
        "of control ticks. The split between a learned high level and a geometric safety layer does its job.",
        "**Language controls are inconclusive** at this success rate: final distances of 3.18 m (normal), 3.50 m "
        "(blank) and 2.95 m (shuffled) on the same 10 episodes.",
    ])
    rep.h2("14.1 Offline: does the model predict the expert's command?")
    rep.p("To see what the model learned, it was given recorded frames (image, state, instruction) from held-out "
          "demonstrations and its first predicted command was compared with the expert's at that frame "
          "(`scripts/offline_actions.py`).")
    rep.table(["Predictor (val split, 73 frames)", "MAE vx (m/s)", "MAE wz (rad/s)", "turns the right way"],
              [["zero command", "0.121", "0.300", "0 %"], ["mean training command", "0.121", "0.300", "73 %"],
               ["**repeat the previous command** (it is in the state input)", "**0.009**", "**0.056**", "88 %"],
               ["SmolVLA, 500 steps", "0.042", "0.084", "92 %"], ["SmolVLA, 1,500 steps", "0.024", "0.067", "**94 %**"]],
              caption="Offline action test (`results/eval/offline_actions_val.json`). \"Right way\": frames where the "
                      "expert turns faster than 0.1 rad/s.", widths=[3.0, 1.0, 1.0, 1.2])
    rep.p("Training helps, and the model is far better than a constant command, **but simply repeating the previous "
          "command is better still**, except on the turn direction. At 10 Hz the expert's command changes little "
          "from one step to the next, so the previous command, which the state contains, nearly gives the answer. "
          "This is the copycat shortcut of behaviour cloning with action history (Wen et al., 2020; de Haan et al., "
          "2019). It explains the closed-loop behaviour: a policy that continues what it was doing never decides to "
          "stop. A second effect is covariate shift: the demonstrations are clean expert paths, so once the dog drifts "
          "off them the images look unlike anything in training (Ross et al., 2011).")

    rep.h1("15. Results on the real Go2")
    rep.h2("15.1 Offline check on real held-out demonstrations")
    rep.p("Before driving, the GPU models were compared on the 11 held-out real demos (every 10th frame):")
    rep.table(["Model", "MAE vx (m/s)", "MAE wz (rad/s)", "turn direction right", "walk direction within 45°"],
              [["sim_only_gpu", "0.108", "0.189", "47 %", "87 %"], ["sim_real_gpu (wrong action frame)", "0.122", "0.363", "67 %", "74 %"],
               ["sim_real_v2_gpu", "0.060", "0.295", "69 %", "90 %"], ["sim_real_v3_gpu", "0.067", "0.298", "72 %", "91 %"],
               ["baseline: repeat the previous command", "0.031", "0.082", "78 %", "92 %"],
               ["baseline: stand still", "0.174", "0.125", "0 %", "0 %"]],
              caption="Offline check on the 11 held-out real demos (`results/eval/offline_actions_real_test_*.json`).",
              widths=[2.4, 0.9, 0.9, 1.1, 1.2])
    fig(rep, FIG / "q2_offline_real.png", "Offline check on the held-out real demos: how often each model turns and "
        "walks the same way as the operator.", 6.0)
    rep.p("Real demonstrations improve the forward speed and turn direction over the simulator-only model (47 % → "
          "69–72 %), but every model is beaten by repeating the previous command (78 %), the same copycat shortcut as "
          "in simulation, and the models over-turn (turn-rate error larger than standing still).")
    rep.h2("15.2 The VLA alone on the dog")
    rep.p("Driven by the VLA alone, the dog did not reach its targets. Asked for the red box, it walked under a "
          "table and overshot by 0.9 m (tape). Asked for the black backpack (to its right), it walked 6.7 m mostly "
          "straight ahead and then right, nowhere near it. The real runs also exposed four problems the simulator "
          "did not have, each found from the logs and fixed (the affected runs are kept as INVALID and not counted; "
          "`results/deploy/NOTES.md`):")
    rep.bullets([
        "**Wrong action frame in the first real fine-tune:** on the dog it commanded reverse-left on almost every "
        "step; the demos were corrected and the model retrained (sim_real_v2).",
        "**LiDAR ghost points** 0.53–0.58 m high, probably a person who leaned over the dog, kept in the voxel map and "
        "blocking the safety layer; points above 0.50 m are now ignored (the Go2 is about 0.40 m tall).",
        "**The Go2's gait dead zone:** commands of 0.10–0.16 m/s barely move it (0.01–0.02 m/s measured), and the "
        "model often asked for such speeds; forward commands are now mapped onto 0.20–0.30 m/s.",
        "**The dog's built-in obstacle avoidance** was on in all early runs and stopped it far from objects; it is now "
        "switched off for each run (Phase 2's safety layer is the obstacle stop) and restored afterwards.",
    ])
    rep.h2("15.3 Detector-guided VLA")
    rep.p("To ground the instruction, YOLO-World (an open-vocabulary detector, `yolov8s-worldv2`, taken from the "
          "dog's own Phase 2 software) is given the room's object names as text classes and looks for the "
          "instructed one in every full-resolution camera frame (9–11 ms on the GPU). While it sees the target, "
          "the target's bearing steers the dog (turning on the spot first if it is more than 25° off) and the "
          "forward speed is the VLA's, at least 0.26 m/s; the dog has **arrived** when the LiDAR return along that "
          "bearing is within 0.70 m of its nose, and **blocked** when the LiDAR is close but the target's foot in the "
          "image is still far (something else in the way). When it does not see the target the VLA drives, and after "
          "4 s the dog turns in place to look, one full turn at most. The language therefore still selects the "
          "target, through the detector's text classes and the VLA's instruction. In the simulator, with a "
          "ground-truth stand-in for the detector, the run's arrived / blocked verdict agreed with the simulator's "
          "success in 8 of 8 episodes.")
    fig(rep, FIG / "q2_detector_recall.png", "How often YOLO-World finds each lab object in the last 40 % of the real "
        "demos (confidence 0.2). The red box is found only as \"red storage box\" (the alias used); the vacuum is "
        "never found under any name, so it was removed from the real runs.", 4.8)
    fig(rep, FIG / "q2_gui_frame.png", "The operator window during a real run (`real/deploy_gui.py`, recorded as "
        "gui.mp4): camera with detections and target bearing; top-down LiDAR with the VLA's planned path (blue), the "
        "command sent (white) and the target (green); below, the mission and every number sent to the dog.", 6.4)
    rep.h2("15.4 Final real-dog results")
    lrows = [r for r in csv.DictReader(open(Q2 / "real" / "lab_sheet_s1.csv")) if r["checkpoint"] == "sim_real_v3_det"]
    rep.table(["Run", "Instruction", "Phrasing", "Printed result", "Nose to target (tape)", "Success"],
              [[r["run"].replace("L2_sim_real_v3_det_", ""), r["instruction"],
                "training" if r["phrasing(train/test)"].strip() == "train" else "held out",
                r["result_printed"].split(" (")[0], (r["nose_to_target_m"].strip() + " m") if r["nose_to_target_m"].strip() else "–",
                "**yes**" if r["success(y/n)"].strip() == "y" else "no"] for r in lrows],
              caption="Final real runs, SmolVLA v3 + YOLO-World guidance, 8 December 2026 (`real/lab_sheet_s1.csv`).",
              widths=[0.5, 2.3, 0.8, 1.1, 1.1, 0.6])
    fig(rep, FIG / "q2_partb_results.png", "Real-dog results by object: 4 of 6 successes.", 4.6)
    fig(rep, FIG / "final_q2_real_bin.png", "Run 12, \"stop next to the blue bin\" (held-out phrasing), from the "
        "dog's front camera: the detector holds the bin in view, the dog walks down the aisle and stops 0.70 m in "
        "front of it (`results/deploy/L2_sim_real_v3_det_12/`).", 6.6)
    rep.bullets([
        "**4 of 6 runs succeeded**: the black backpack and the blue bin twice each, with training and held-out "
        "phrasings alike (2 of 3 each); no contact, no wrong object, no take-over.",
        "**Both red-box runs failed.** In run 00 the dog was sent 0.20 m/s, too slow for its gait, and stopped 1.5 m "
        "away (the minimum speed was raised to 0.26 m/s afterwards). In run 13 the LiDAR along the box's bearing hit "
        "something beside the dog 0.6 s after the start, and the run ended \"arrived\"; the image check that catches "
        "this for floor objects cannot run for the red box, which sits on a cabinet above the camera's horizon.",
        "Runs 01 and 03 reached their final positions but did not end themselves: the safety layer slowed the dog "
        "below its gait dead zone about 0.7 m from the target. After raising the arrival distance (0.45 → 0.70 m) "
        "and adding a stall check, runs 10 and 12 ended \"arrived\" on their own.",
    ])

    rep.h1("16. Discussion (Question 2)")
    rep.bullets([
        "**The pipeline works end to end**: simulator and real data collection, conversion to LeRobot, CPU and GPU "
        "fine-tuning, closed-loop simulator evaluation with language controls, offline analysis, and real-dog "
        "deployment with a live operator view and a safety layer. Nothing collided in 70 simulated and all real runs.",
        "**The VLA alone did not learn to ground the instruction** in the training budget: the short CPU fine-tune "
        "reached 2/70 in simulation, and with 46 real demonstrations the GPU models did not reach their targets on "
        "the dog. The offline analysis gives the main reason (copying the previous command) and covariate shift adds "
        "to it. The reliable reaching on the real dog came from the detector and the LiDAR; the language still chose "
        "the target.",
        "**Limitations:** six counted real runs are too few for a success rate with a useful interval; the GPU models "
        "have no closed-loop simulator evaluation yet (the script is ready); the detector finds only three of the four "
        "lab objects; the simulator's flat-shaded objects look unlike real ones.",
        "**What would most likely fix it, in order:** remove the previous command from the state (or add noise to it) "
        "to break the copycat shortcut; collect many more real demonstrations, with DAgger-style corrections where "
        "the operator fixes the dog's mistakes; train longer on the GPU; then rerun the blank / shuffled controls to "
        "measure how much the model uses the language; and ignore \"arrived\" in the first seconds of a run.",
    ])
    rep.h1("17. Deliveries (Question 2)")
    rep.table(["Item", "Where (folder Final_Exam/Q2_VLA_Navigation/)"],
              [["Collected training data", "training_data/: raw_sim (300 train + 4 × 30 test/val demos), raw_real (46 real demos), "
                "lerobot/ (LeRobotDataset v3), README.md, plots/"],
               ["Training code", "scripts/train_smolvla.py, scripts/to_lerobot.py, scripts/collect_sim_demos.py, envs/, vla/"],
               ["Evaluation and deployment", "scripts/evaluate.py, scripts/offline_actions.py, real/deploy.py, real/deploy_gui.py, "
                "vla/target_detector.py"],
               ["Detailed README", "README.md (12 numbered sections; section 9: the real Go2)"],
               ["Word report", "this document; also report/Q2_report.docx"],
               ["Videos", "media/ (expert demos, the VLA in simulation); results/deploy/partb_sim_real_v3_det.mp4 (all six "
                "real runs with the operator window). **All real Go2 runs on YouTube: https://youtu.be/aSE-5tgRA6g**"],
               ["Tests", "tests/ (pytest)"]],
              caption="Question 2 deliveries.", widths=[1.6, 4.9])

    # =========================================================================================== closing
    rep.page_break()
    rep.h1("18. Conclusions")
    rep.p("The two questions reached the real dog by different routes and the contrast is instructive. The "
          "DreamerV3 agent learned from reward in a cheap simulator with domain randomisation, saw the world through "
          "a compact geometric sensor (36 LiDAR sectors), and transferred to the real Go2 with 14 of 16 runs on the "
          "mark. The VLA learned from demonstrations and saw the world through a camera and words: a much richer "
          "input, a model 200 times larger, and a far bigger appetite for data. With the data and compute available "
          "it learned to move like the expert but not yet to choose where to go, and on the real dog it needed an "
          "open-vocabulary detector to ground the instruction (4 of 6).")
    rep.p("Three lessons carry across both questions. **Measure against simple baselines:** holding the last LiDAR "
          "scan beat the world model as a predictor, and repeating the previous command beat the VLA offline; both "
          "comparisons changed how the results are read. **Keep a geometric safety layer outside the learned "
          "policy:** it prevented every collision on the real dog in both questions and every collision of the VLA "
          "in simulation. **Expect the real robot to expose what the simulator hides:** an action-frame bug, the "
          "floor in the LiDAR map, ghost points, the gait dead zone and the dog's own obstacle avoidance were all "
          "found from the real logs, and each was fixed and documented before the counted runs.")

    rep.h1("19. Reproducibility")
    rep.p("Every script takes `--seed` and writes its configuration next to its results; every number in this "
          "report comes from a file a script wrote. The main commands:")
    rep.code("cd Final_Exam/Q1_DreamerV3_WorldModel\n"
             "python -m pytest -q tests\n"
             "python scripts/collect_prefill.py --steps 5000 --seed 0\n"
             "python scripts/ablations.py --parallel 3 --extra --threads 1      # main runs + ablations (resumable)\n"
             "python scripts/evaluate.py --policy dreamer --ckpt results/runs/main_s0/final.pt --tag dreamer_s0\n"
             "python scripts/openloop.py --ckpt results/runs/main_s0/final.pt --horizon 50\n"
             "python scripts/make_plots.py\n"
             "python real/deploy.py --link wifi ...          # real dog: operator only, remote in hand\n\n"
             "cd Final_Exam/Q2_VLA_Navigation\n"
             "python scripts/collect_sim_demos.py --split train --episodes 300\n"
             "python scripts/to_lerobot.py --name go2_vla_nav_sim --splits train\n"
             "python scripts/train_smolvla.py --steps 20000 --batch-size 32 --device cuda\n"
             "python scripts/evaluate.py --policy vla --ckpt <model> --split test_scene\n"
             "python real/deploy.py --detector guide ...     # real dog: operator only\n\n"
             "cd Final_Exam\n"
             "python report/make_final_figures.py && python report/build_report.py --render")

    rep.h1("20. References")
    rep.bullets([
        "D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap, \"Mastering diverse control tasks through world models,\" "
        "Nature 640, 2025; arXiv:2301.04104 (DreamerV3). Code: github.com/danijar/dreamerv3.",
        "D. Hafner, T. Lillicrap, M. Norouzi, J. Ba, \"Mastering Atari with discrete world models,\" ICLR 2021 (DreamerV2).",
        "M. Shukor et al., \"SmolVLA: A vision-language-action model for affordable and efficient robotics,\" "
        "arXiv:2506.01844, 2025.",
        "R. Cadene et al., LeRobot v0.7.0, github.com/huggingface/lerobot.",
        "A.-C. Cheng et al., \"NaVILA: Legged robot vision-language-action model for navigation,\" arXiv:2412.04453, 2024.",
        "T. Cheng et al., \"YOLO-World: Real-time open-vocabulary object detection,\" CVPR 2024.",
        "C. Wen, J. Lin, T. Darrell, D. Jayaraman, Y. Gao, \"Fighting copycat agents in behavioral cloning from "
        "observation histories,\" NeurIPS 2020.",
        "P. de Haan, D. Jayaraman, S. Levine, \"Causal confusion in imitation learning,\" NeurIPS 2019.",
        "S. Ross, G. Gordon, D. Bagnell, \"A reduction of imitation learning and structured prediction to no-regret "
        "online learning\" (DAgger), AISTATS 2011.",
        "The Go2 simulator, Phase 2 navigation stack, safety layer and Wi-Fi link: github.com/CDJ7/Unitree-Dog-Claude-Dog-.",
    ])

    out = FE / "report" / "Final_Exam_report.docx"
    rep.save(out)
    print("wrote", out, "figures:", rep.nfig, "tables:", rep.ntab)
    if a.render:
        pdf, pages = render_pages(out, FE / "report" / "pages")
        print(pdf, len(pages), "pages")


if __name__ == "__main__":
    main()
