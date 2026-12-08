"""Build report/Final_Exam_report.docx: the combined ENG 6010 Final Exam report, structured as the exam asks.

    ~/venv_vla/bin/python report/make_figures.py
    ~/venv_vla/bin/python report/build_report.py --render      # --render: also PDF + page PNGs in report/pages/

Q1 follows the question's items (training data collection in simulation and on the real dog, the three questions,
the deliveries); Q2 follows its items (task, VLA model, data, training, results, deliveries). Every number comes
from a result file of the question folders, named in the text or the table caption; the per-question READMEs hold
the full detail.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

FE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FE))
from common.docx_report import Report, render_pages  # noqa: E402

Q1, Q2 = FE / "Q1_DreamerV3_WorldModel", FE / "Q2_VLA_Navigation"
P1, FIG = Q1 / "results" / "plots", FE / "report" / "figures"
REPO = "github.com/CDJ7/ENG6010"


def fig(rep, path, caption, width=6.0):
    if Path(path).exists():
        rep.figure(str(path), caption, width_in=width)
    else:
        rep.p(f"[figure missing: {Path(path).relative_to(FE)}]", italic=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    rep = Report("ENG 6010 Final Exam: Learning-Based Navigation on the Unitree Go2",
                 "Question 1: a DreamerV3 world model · Question 2: a vision-language-action model (SmolVLA)",
                 f"Code, data, logs and videos: {REPO}, folder Final_Exam/")

    # ------------------------------------------------------------------ overview
    rep.h1("Overview")
    rep.p("Both questions follow the same process: collect training data in a simulator (and on the real dog), "
          "train a learned policy, test it in simulation on settings it never saw, then run it on the real Unitree "
          "Go2 over the lab Wi-Fi with a LiDAR safety layer and an operator holding the remote, and measure the "
          "result with a tape. Question 1 trains a DreamerV3 world model that drives the dog to a goal point while "
          "avoiding obstacles. Question 2 fine-tunes a vision-language-action model, SmolVLA, to walk to the object "
          "an instruction names (\"go to the blue bin\").")
    rep.table(["", "Question 1: DreamerV3", "Question 2: SmolVLA"],
              [["Input", "36-ray LiDAR, goal distance + bearing, velocity, previous action",
                "front camera, velocity, previous command, the instruction"],
               ["Output", "velocity command vx, vy, wz at 10 Hz", "velocity command vx, vy, wz at 10 Hz"],
               ["Training data", "5,073 random warm-up steps + 60,394 closed-loop steps (2-D twin); 24 real drives",
                "300 simulator demos (52,968 frames) + 46 real demos"],
               ["Held-out simulation", "98 % success, 3 unseen MuJoCo buildings (seed 0)",
                "0-10 % (CPU fine-tune), language not yet used"],
               ["Real Go2", "14 / 16 runs within 0.35 m of the goal", "VLA alone: 0 / 2; with YOLO-World guidance 4 / 6"]],
              caption="The two questions at a glance (sources in each section).", widths=[1.2, 2.6, 2.6])

    # ================================================================== Q1
    rep.page_break()
    rep.h1("Question 1: DreamerV3 world model")
    rep.h2("1.1 Task and data format")
    rep.p("The Go2 must walk to a goal point 1.5-6 m away in a building with furniture and random obstacles. "
          "Success: the robot centre within 0.35 m of the goal, no collision, within 40 s. The policy acts at 10 Hz.")
    rep.table(["", "Content", "Size"],
              [["Input x_t", "LiDAR: nearest return per 10° sector, 36 sectors, clipped to 3 m; goal [ρ, θ] in the "
                "body frame; measured velocity [vx, vy, wz]; previous action", "45 numbers"],
               ["Output a_t", "actions in [-1, 1]³ mapped to vx 0-0.3 m/s, vy ±0.15 m/s, wz ±0.5 rad/s", "3 numbers"],
               ["Reward r_t", "progress toward the goal (m) - 0.005 per step; -10 on collision; +10 on arrival", "1"],
               ["Flags", "is_first, is_last, is_terminal (no value bootstrap after arrival / collision)", "3"]],
              caption="Training data format, one .npz per episode (Q1 training_data/README.md section 2).",
              widths=[1.0, 4.4, 1.0])

    rep.h2("1.2 Training data collection")
    rep.h3("Simulated dog data")
    rep.bullets([
        "Random warm-up (prefill): 5,073 steps, 49 episodes, 8.5 min of simulated time, uniformly random velocity "
        "actions (vx, vy, wz) before any network is used; 46 of the 49 episodes end in a collision, which is what "
        "fills the replay buffer with bumps, turns and wall hits (training_data/sim_prefill/, stats.json).",
        "Closed-loop exploration and replay: after the warm-up, every 2 environment steps the transition "
        "(obs x, action, reward, is_first, is_terminal) is logged to the replay buffer and one update is run on a "
        "batch of 16 sequences of 64 steps (world model, then actor-critic). The main run collected 60,394 steps "
        "in 514 episodes this way (training_data/sim_replay/).",
        "Domain randomisation: every reset() builds a new room, corridor or one of three training houses with "
        "random boxes, cylinders and goal points, and randomises control lag, velocity noise, LiDAR dropout and "
        "speed scaling, so the model learns obstacle geometry rather than one room. Training runs in a fast 2-D "
        "twin of the Go2; testing uses the full MuJoCo Go2 in three buildings never used in training.",
    ])
    rep.h3("Real dog data")
    rep.p("24 teleoperated drives on the real Go2 (4,309 steps, 7.2 min, 6 Dec 2026): three drives to a taped goal "
          "on each of four courses and 12 free drives around the obstacles, recorded over the lab Wi-Fi with "
          "real/record_teleop.py and converted to the same replay format by real/convert_to_replay.py "
          "(training_data/real_teleop/). The dog was driven from the laptop keyboard (the same velocity commands as "
          "the handheld controller, but logged by our code). These episodes test the world model on real LiDAR "
          "(section 1.4); one recording bug was found and fixed: over Wi-Fi the dog reports its velocity already in "
          "the body frame, and the recorder had rotated it a second time (real/fix_wifi_action_frame.py).")

    rep.h2("1.3 Model and training code")
    rep.p("A compact PyTorch DreamerV3 written for this project (Q1 folder dreamer/, training script "
          "scripts/train.py): an RSSM world model with a GRU deterministic state h_t (256 units) and a 32 × 32 "
          "categorical stochastic state z_t; decoder, reward (two-hot over 255 symlog bins) and continue heads; KL "
          "balancing with free bits; an actor-critic trained on 15-step imagined rollouts with λ-returns, return "
          "normalisation and a REINFORCE actor gradient, as in the paper. It is sized for the 4-core CPU it was "
          "trained on (MLP units 128 instead of 256, 256 imagination starts per update). Three seeds of the main "
          "model ran 60,000 environment steps each (7.6 h); the ablations 25,000 steps with 2-3 seeds.")
    fig(rep, P1 / "q1_main_learning_curves.png", "Learning in the 2-D twin, three seeds: success, collision and SPL "
        "on 30 fixed held-out episodes every 5,000 steps (results/runs/main_s*/eval.csv).", 6.0)

    rep.h2("1.4 Results")
    rep.h3("Held-out simulation")
    rep.table(["Policy", "Success", "Collision", "SPL"],
              [["random actions", "10 %", "90 %", "0.08"],
               ["Phase 2 planner (map + planner + safety layer)", "95 %", "0 %", "0.91"],
               ["DreamerV3 seed 0", "98 %", "1.7 %", "0.94"],
               ["DreamerV3 seed 1", "95 %", "5 %", "0.89"],
               ["DreamerV3 seed 2", "100 %", "0 %", "0.94"],
               ["DreamerV3 seed 0 + safety layer", "98 %", "1.7 %", "0.94"]],
              caption="MuJoCo Go2 in three buildings never seen in training, 60 identical episodes per policy "
                      "(results/eval_mujoco/*.json).", widths=[3.4, 1.0, 1.0, 1.0])
    rep.p("The policy trained only in the 2-D twin transfers to the legged MuJoCo robot almost without loss "
          "(seed 0: 100 % in the twin, 98 % in MuJoCo). On a harder set with 4-10 m routes, DreamerV3 seed 0 "
          "reaches 93 % while the Phase 2 planner reaches 37 %: its planner reports no path on its inflated map "
          "and never starts, whereas the learned policy needs no map.")
    fig(rep, P1 / "q1_mujoco_eval.png", "Held-out MuJoCo evaluation, standard set (results/eval_mujoco/).", 5.6)
    rep.h3("How good is the world model?")
    rep.p("Fed real actions after 10 steps of context, the model imagines the LiDAR open loop. Its mean error is "
          "0.26 m one step ahead and 1.05 m fifty steps ahead on MuJoCo episodes, and 0.31 m / 1.00 m on the real "
          "dog's episodes (results/openloop/), so a model trained only in the 2-D twin predicts real LiDAR nearly "
          "as well as simulated LiDAR.")
    fig(rep, P1 / "q1_dream_vs_real_sim_frames.png", "Dream vs reality: real LiDAR and the world model's open-loop "
        "imagination of it (media/q1_dream_vs_real_sim.mp4).", 6.0)
    rep.h3("Real Go2")
    rep.p("The sim-trained actor drove the real Go2 over Wi-Fi with Phase 2's LiDAR safety layer: 14 of 16 runs "
          "stopped within 0.35 m of the taped goal (15 / 16 by odometry), on four courses (open floor, a box on the "
          "line, a 1 m gap, a chair and a bin), with no contact and no operator take-over. A mirror-symmetric "
          "policy (the actor averaged with its left-right mirror) removed a left drift seen in the first real runs.")
    fig(rep, Q1 / "media" / "q1_real_runs.png", "The 16 counted real runs, top-down from the dog's odometry "
        "(media/q1_real_runs.json).", 6.0)

    rep.h2("1.5 Answers to the three questions")
    rep.h3("Why a deterministic recurrent state h_t and a discrete categorical state z_t, not one Gaussian vector?")
    rep.p("h_t is the output of a GRU: deterministic memory that carries information over many steps with a stable "
          "gradient through time. The navigation policy needs it, because obstacles leave the LiDAR's view as the "
          "dog turns. z_t holds what is uncertain about the current step. As 32 categorical variables of 32 classes "
          "it can represent several distinct futures at once (a gap on the left or on the right) instead of "
          "averaging them, its KL term is bounded and easy to balance against reconstruction (with free bits), and "
          "straight-through gradients make it trainable. A single Gaussian vector must describe both memory and "
          "uncertainty with one unimodal distribution: it blurs alternatives and its KL term competes with the "
          "reconstruction, so the posterior either collapses or ignores the prior.")
    rep.table(["Latent variant (25k steps)", "2-D success (per seed)", "decoder loss", "KL (nats)"],
              [["h + 32 × 32 categorical z (DreamerV3)", "82 % (87, 83, 77)", "0.56-0.58", "1.8"],
               ["one diagonal Gaussian z, no h", "38 % (0, 77)", "1.34-1.35", "8.1-8.6"],
               ["categorical z, no h", "48 % (30, 67)", "1.28-1.30", "2.6-2.8"]],
              caption="Latent ablation (Q1 README section 8.1, results/runs/abl_*/).", widths=[2.8, 1.6, 1.0, 1.0])
    fig(rep, P1 / "q1_ablation_latent_success.png", "Latent ablation: success after 25,000 steps, dots are seeds.", 4.6)
    rep.p("Measured: only the DreamerV3 latent learns reliably in the budget. Without h the model cannot remember "
          "(decoder loss more than twice as high) and the Gaussian variant failed completely on one seed.")

    rep.h3("How do symlog predictions and two-hot binned rewards / values prevent gradient explosions?")
    rep.p("With a squared-error loss the gradient is proportional to the error, so a target 100 times larger gives "
          "gradients 100 times larger, and returns of different tasks or reward scales differ by orders of "
          "magnitude. symlog(x) = sign(x)·ln(1 + |x|) compresses large magnitudes while staying linear near zero: the "
          "decoder and the targets live in symlog space, so a 100× reward produces a target only a few units larger. "
          "Rewards and values are predicted as a categorical distribution over 255 bins spaced in symlog space; the "
          "target is \"two-hot\" (split between the two nearest bins) and the loss is cross-entropy, whose gradient "
          "with respect to each logit is the difference of two probabilities and therefore bounded by 1 whatever "
          "the reward's size. The prediction is the expectation over the bins, mapped back with symexp.")
    rep.table(["Variant (25k steps)", "2-D success", "median grad norm (world model / critic)", "largest",
               "updates clipped"],
              [["symlog + two-hot", "82 %", "5.3 / 1.9", "92 / 10", "0 % / 0 %"],
               ["two-hot, rewards × 100", "72 %", "5.6 / 3.2", "92 / 10", "0 % / 0 %"],
               ["plain MSE", "32 %", "18.6 / 3.7", "178 / 31", "0 % / 0 %"],
               ["plain MSE, rewards × 100", "28 %", "1,689 / 173", "323,251 / 2,342", "59 % / 87 %"]],
              caption="Symlog / two-hot ablation (Q1 README section 8.2).", widths=[1.8, 0.8, 1.6, 1.2, 1.0])
    fig(rep, P1 / "q1_ablation_symlog_grads.png", "Gradient norms with and without symlog / two-hot.", 5.4)
    rep.p("Measured: with symlog and two-hot, multiplying the rewards by 100 leaves the gradients unchanged; with "
          "MSE the gradients grow about 100×, are clipped on most updates, and learning fails.")

    rep.h3("Why train the actor-critic on a short H = 15 latent rollout and not a whole 1,000-step episode?")
    rep.p("Three reasons. (1) The world model's error compounds: its imagined LiDAR is 0.26 m off one step ahead "
          "and 1.05 m off fifty steps ahead, so returns imagined hundreds of steps ahead would train the actor on "
          "fiction. (2) The critic's λ-return bootstraps from the value at the end of the rollout, so the actor "
          "still optimises the long-term return; 15 steps (1.5 s) only have to be accurate locally. (3) Cost: "
          "memory and time grow linearly with H and the actor's gradient through a long imagined chain fades.")
    rep.table(["H", "2-D success at 25k (per seed)", "s / update", "actor gradient norm", "extra RAM / update"],
              [["5", "78 % (73, 83)", "0.33", "0.53-0.64", "177 MB"],
               ["15 (DreamerV3)", "82 % (87, 83, 77)", "0.46", "0.17-0.31", "200 MB"],
               ["50", "90 % (90, 90)", "0.93", "0.07-0.15", "372 MB"],
               ["200", "0 % after 2k steps (1 seed)", "10.7", "0.014", "1,057 MB"]],
              caption="Imagination horizon sweep (Q1 README section 8.3).", widths=[1.0, 1.8, 0.9, 1.3, 1.3])
    fig(rep, P1 / "q1_ablation_horizon.png", "Horizon sweep: success and cost per update.", 5.4)
    rep.p("Measured: H = 5 is too short to see around an obstacle; H = 50 was better than 15 here (90 % vs 82 %) at "
          "twice the cost; H = 200 costs 23 times as much per update, its actor gradient is 12-22 times smaller, and it "
          "could not be trained in the budget. A 1,000-step rollout would be worse on all three counts.")

    rep.h2("1.6 Deliveries (Q1)")
    rep.table(["Item", "Where"],
              [["Collected training data", "Final_Exam/Q1_DreamerV3_WorldModel/training_data/ (sim_prefill, sim_replay, "
                "real_teleop, with README.md and stats.json)"],
               ["Training code", "dreamer/ (world model, actor-critic, replay), scripts/train.py, envs/"],
               ["Detailed README", "Q1_DreamerV3_WorldModel/README.md (13 sections)"],
               ["Word report", "this document, and Q1_DreamerV3_WorldModel/report/Q1_report.docx"],
               ["Videos (simulation and real dog)", "media/ and media/YOUTUBE.md (links to be added after upload)"]],
              caption="Where each requested item is in the repository.", widths=[1.8, 4.6])

    # ================================================================== Q2
    rep.page_break()
    rep.h1("Question 2: Dog VLA model training")
    rep.h2("2.1 The task")
    rep.p("Language-instructed object navigation: the dog hears an instruction such as \"go to the red box\" and "
          "must walk to that object and stop in front of it, among several objects of which some share its colour "
          "or its type. It is the navigation use of a VLA shown in class, made practical for the Go2: the same "
          "front camera and velocity interface as the real dog, success measurable with a tape, and a clear test of "
          "whether the model reads the language (same scene, different instruction, different goal).")
    rep.table(["", "Choice"],
              [["Input", "front camera (320 × 240, centre-cropped to 4:3), measured velocity + previous command, the instruction"],
               ["Output", "velocity command [vx, vy, wz] at 10 Hz, clamped to vx -0.1-0.3 m/s, vy ±0.15 m/s, wz ±0.5 rad/s"],
               ["Success", "the dog stops within 0.75 m of the instructed object, facing it (real dog: nose to object, tape)"],
               ["Safety", "Phase 2's LiDAR safety layer filters every command (stops 0.40 m from obstacles); remote stop"]],
              caption="Q2 task definition (Q2 README section 1).", widths=[1.0, 5.4])

    rep.h2("2.2 The VLA model")
    rep.p("SmolVLA (lerobot/smolvla_base, 450 M parameters; Shukor et al., 2025), fine-tuned with LeRobot 0.7.0. It "
          "combines the SmolVLM2 vision-language backbone with a 100 M-parameter flow-matching action expert that "
          "outputs chunks of 50 continuous actions. Reasons for the choice: it is pretrained on robot data, it fits "
          "and fine-tunes on the lab's 12 GB RTX 4000 Ada GPU (larger VLAs such as OpenVLA, 7 B, do not), it "
          "outputs continuous actions that map directly to the Go2's velocity command, and LeRobot provides the "
          "dataset format and training loop. Following NaVILA's two-level design, the VLA decides the motion and "
          "the dog's own controller walks; the LiDAR safety layer has the last word.")

    rep.h2("2.3 Training data")
    rep.bullets([
        "Simulator demonstrations: an expert (Phase 2's planner, which knows the target's position) drives the "
        "MuJoCo Go2 to the named object while the front camera, state, command and instruction are recorded at 10 Hz. "
        "Objects: boxes, chairs, a cone and trash cans in several colours; instruction templates; random lighting, "
        "colour jitter and starts. 300 training episodes (52,968 frames, 88 min) in three buildings, 95 % expert "
        "success, plus four test splits of 30: new placements, held-out phrasings, held-out buildings, validation.",
        "Real demonstrations: 46 drives on the real Go2 in the lab (layout L2: a red box, a black backpack, a "
        "blue bin and a vacuum), driven from the laptop keyboard and recorded with real/record_demos.py; 35 for "
        "training and 11 held out. The same Wi-Fi action-frame bug as in Q1 was found and corrected in all 46.",
        "All of it is in Q2_VLA_Navigation/training_data/ (raw episodes, the LeRobotDataset versions, a README).",
    ])
    fig(rep, Q2 / "training_data" / "plots" / "example_frames.png", "Example simulator training frames with their "
        "instructions (training_data/plots/).", 6.0)

    rep.h2("2.4 Training")
    rep.table(["Model", "Data", "Steps", "Time", "Final loss"],
              [["CPU proof", "simulator", "500 + 1,000 (batch 8)", "9.1 h (CPU)", "0.322"],
               ["sim_only_gpu", "simulator", "20,000 (batch 32)", "5.6 h", "0.085"],
               ["sim_real_v2_gpu", "simulator + real (×3), fixed action frame", "4,000 from sim_only", "67 min", "0.547"],
               ["sim_real_v3_gpu", "real, vacuum renamed \"black vacuum\"", "1,000 from v2", "17 min", "0.728"]],
              caption="Fine-tuning runs (results/train/<run>/done.json; training code scripts/train_smolvla.py, "
                      "scripts/to_lerobot.py).", widths=[1.3, 2.3, 1.3, 0.8, 0.8])

    rep.h2("2.5 Results")
    rep.h3("Simulation")
    rep.p("The CPU fine-tune (1,500 steps, 25 % of one epoch) was evaluated closed-loop in MuJoCo: 0 / 20 successes "
          "in held-out buildings and 1 / 10 each for new placements and held-out phrasings, against 60-100 % for "
          "the expert. With a blank or shuffled instruction it also scored 0 %, so the short fine-tune had not yet "
          "learned to use the language (results/eval/sim2_*.json). The GPU models were not evaluated closed-loop "
          "in simulation in the time available; they were checked offline on real held-out demos instead.")
    fig(rep, FIG / "q2_offline_real.png", "Offline check on the 11 held-out real demos: how often the model's "
        "command turns and walks the same way as the operator's (results/eval/offline_actions_real_test_*.json).", 6.2)
    rep.p("Real demonstrations improve the turn direction from 47 % (simulator only) to 69-72 %, but every model is "
          "beaten by simply repeating the previous command (78 %). The previous command is part of the model's "
          "input and copying it is an easy shortcut (the copycat problem of imitation learning), which matches "
          "what the dog did: it kept doing what it was doing rather than turning to the named object.")
    rep.h3("Real dog: the VLA alone")
    rep.p("Run on the real Go2 with only the VLA, the dog did not reach its target: asked for the red box it walked "
          "under a table and overshot by 0.9 m; asked for the black backpack (to its right) it walked 6.7 m ahead "
          "and then right. The real runs also exposed three problems the simulator did not have, each fixed: the "
          "action-frame bug in the recordings; the Go2's gait dead zone (velocity commands below about 0.16 m/s "
          "barely move it, so small commands were raised to a walking speed); and LiDAR ghost points at 0.53-0.58 m "
          "that blocked the safety layer (points above 0.50 m are now ignored). The dog's built-in obstacle "
          "avoidance, which stops far from objects, is switched off during a run and restored after it.")
    rep.h3("Real dog: detector-guided VLA")
    rep.p("To ground the instruction, YOLO-World (an open-vocabulary detector, taken from the dog's own Phase 2 "
          "software) is given the room's object names as text and looks for the instructed one in every camera "
          "frame (about 10 ms on the GPU). While it sees the target, the target's bearing steers the dog and the "
          "LiDAR range along that bearing decides when it has arrived; a check against the box position in the "
          "image reports \"blocked\" when something else is in the way. When it does not see the target the VLA "
          "drives, and after 4 s the dog turns in place to look for it. The detector finds the blue bin and the "
          "backpack well, the red box only when asked for a \"red storage box\", and never the vacuum, which was "
          "therefore removed from the real runs.")
    fig(rep, FIG / "q2_detector_recall.png", "How often YOLO-World finds each object in the last 40 % of the real "
        "demos (Q2 results/deploy/NOTES.md).", 4.8)
    fig(rep, FIG / "q2_gui_frame.png", "The operator window during a real run (real/deploy_gui.py, recorded as "
        "gui.mp4): camera with detections and target bearing; top-down LiDAR with the VLA's planned path (blue), "
        "the command sent (white) and the target (green); below, the mission and every number sent to the dog.", 6.2)
    rep.table(["Run", "Instruction", "Phrasing", "Nose to target (tape)", "Success"],
              [["00", "go to the red box", "training", "1.5 m", "no"],
               ["01", "walk to the black backpack", "training", "0.75 m", "yes"],
               ["03", "go to the blue bin and stop", "training", "0.70 m", "yes"],
               ["10", "please approach the black backpack", "held out", "0.70 m", "yes"],
               ["12", "stop next to the blue bin", "held out", "0.70 m", "yes"],
               ["13", "please approach the red box", "held out", "- (false \"arrived\" at the start)", "no"]],
              caption="Final real-dog runs, SmolVLA v3 + YOLO-World guidance, 8 Dec 2026 "
                      "(real/lab_sheet_s1.csv, tag sim_real_v3_det).", widths=[0.5, 2.3, 0.9, 1.9, 0.7])
    fig(rep, FIG / "q2_partb_results.png", "Real-dog results by object: 4 / 6.", 4.6)
    rep.p("4 of 6 runs succeeded: the backpack and the bin twice each, with both training and held-out phrasings; "
          "no contact, no wrong object, no take-over. Both red-box runs failed: in run 00 the dog was sent 0.20 m/s, "
          "too slow for its gait, and stopped 1.5 m away (the minimum speed was then raised to 0.26 m/s); in run 13 "
          "the LiDAR along the target's bearing hit something beside the dog in the first second and the run "
          "ended \"arrived\". The red box sits on a cabinet above the camera's horizon, so the image check that "
          "catches this for floor objects cannot run for it.")

    rep.h2("2.6 Discussion and limitations")
    rep.bullets([
        "The pipeline works end to end (simulator data, real data, GPU fine-tune, real dog, live operator view), "
        "but with 46 real demos the VLA alone did not learn to ground the instruction on the real dog; the reliable "
        "reaching came from the detector and the LiDAR. The language still selects the target, through the "
        "detector's text classes.",
        "Six real runs are too few for a success rate with a useful confidence interval; the GPU models still need "
        "a closed-loop simulator evaluation (the script is ready).",
        "Next: many more real demonstrations, DAgger-style corrections where the operator fixes the dog's mistakes, "
        "removing the previous command from the input to break the copycat shortcut, and an arrival check that "
        "ignores the first seconds of a run.",
    ])

    rep.h2("2.7 Deliveries (Q2)")
    rep.table(["Item", "Where"],
              [["Collected training data", "Final_Exam/Q2_VLA_Navigation/training_data/ (raw_sim, raw_real, lerobot/, README.md)"],
               ["Training code", "scripts/train_smolvla.py, scripts/to_lerobot.py, scripts/collect_sim_demos.py, vla/"],
               ["Detailed README", "Q2_VLA_Navigation/README.md (section 9: the real Go2)"],
               ["Word report", "this document"],
               ["Videos (simulation and real dog)", "media/ (simulation), results/deploy/partb_sim_real_v3_det.mp4 (all "
                "six real runs with the operator window); links in media/YOUTUBE.md after upload"]],
              caption="Where each requested item is in the repository.", widths=[1.8, 4.6])

    rep.h1("References")
    rep.bullets([
        "D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap, \"Mastering diverse control tasks through world models,\" "
        "Nature, 2025 (DreamerV3).",
        "M. Shukor et al., \"SmolVLA: A vision-language-action model for affordable and efficient robotics,\" "
        "arXiv:2506.01844, 2025.",
        "LeRobot v0.7.0, github.com/huggingface/lerobot.",
        "A.-C. Cheng et al., \"NaVILA: Legged robot vision-language-action model for navigation,\" arXiv:2412.04453, 2024.",
        "T. Cheng et al., \"YOLO-World: Real-time open-vocabulary object detection,\" CVPR 2024.",
        "C. Wen et al., \"Fighting copycat agents in behavioral cloning from observation histories,\" NeurIPS 2020.",
        "The Go2 simulator, Phase 2 navigation stack and Wi-Fi link: github.com/CDJ7/Unitree-Dog-Claude-Dog-.",
    ])

    out = FE / "report" / "Final_Exam_report.docx"
    rep.save(out)
    print("wrote", out)
    if a.render:
        render_pages(out, FE / "report" / "pages")


if __name__ == "__main__":
    main()
