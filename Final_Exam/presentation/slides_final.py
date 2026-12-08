"""
slides_final.py - the eight slides of the Final Exam talk (about 5 minutes).

Every number on a slide comes from a file a script wrote; the file is named in the comment next to it.
Videos play inside the slides (Clip below); they come from the question folders' media/ and results/deploy/.
"""

import os

import cv2
import numpy as np

from engine import *  # noqa: F401,F403
from engine import Slide

FE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # Final_Exam/
Q1 = os.path.join(FE, "Q1_DreamerV3_WorldModel")
Q2 = os.path.join(FE, "Q2_VLA_Navigation")
C1, C2, REAL, BAD = SKY, AMBER, GREEN, CORAL         # Q1, Q2, real dog, problems


# ============================================================ helpers
class Clip:
    """A looping video drawn into a design-space rectangle (aspect kept). Decodes sequentially with OpenCV."""

    def __init__(self, path, speed=1.0, max_w=960, start_s=0.0):
        self.path, self.speed, self.max_w, self.start_s = path, speed, max_w, start_s
        self.cap, self.idx, self.img, self.n, self.fps = None, -1, None, 1, 10.0

    def _open(self):
        self.cap = cv2.VideoCapture(self.path)
        self.n = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 10.0
        self.idx = -1

    def frame(self, t):
        if self.cap is None:
            if not os.path.exists(self.path):
                return None
            self._open()
        want = int((t + self.start_s) * self.fps * self.speed) % self.n
        if want < self.idx:                                   # looped: start again
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.idx = -1
        steps = 0
        while self.idx < want and steps < 8:                  # never decode more than 8 frames per draw
            ok, f = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.idx = -1
                break
            self.idx += 1
            steps += 1
            if f.shape[1] > self.max_w:
                f = cv2.resize(f, (self.max_w, int(f.shape[0] * self.max_w / f.shape[1])), interpolation=cv2.INTER_AREA)
            self.img = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        return self.img

    def draw(self, s, t, rect, label=None, color=TEXT):
        x, y, w, h = rect
        rrect(s, CODE_BG, rect, 10)
        img = self.frame(t)
        if img is None:
            text(s, "video not found: " + os.path.basename(self.path), (x + w / 2, y + h / 2), 14, BAD, anchor="center")
            return
        ih, iw = img.shape[:2]
        k = min(w / iw, h / ih)
        dw, dh = iw * k, ih * k
        blit_array(s, img, (x + (w - dw) / 2, y + (h - dh) / 2, dw, dh))
        if label:
            text(s, label, (x + 8, y + h + 6), 13, color, True)


def bars(s, x, y, w, items, vmax=100.0, unit="%", row=34, label_w=210, appear=1.0):
    """Horizontal bars: items = [(label, value, colour, note)]."""
    for i, (lab, v, col, note) in enumerate(items):
        yy = y + i * row
        text(s, lab, (x, yy + 4), 14, TEXT)
        bw = (w - label_w - 70) * max(0.0, min(1.0, v / vmax)) * appear
        rrect(s, CARD2, (x + label_w, yy, w - label_w - 70, row - 10), 6)
        if bw > 1:
            rrect(s, col, (x + label_w, yy, bw, row - 10), 6)
        text(s, f"{v:g}{unit}", (x + label_w + bw + 8, yy + 3), 15, col, True)
        if note:
            text(s, note, (x + w - 64, yy + 4), 12, FAINT)


def card(s, rect, title, lines, color, size=14):
    x, y, w, h = rect
    rrect(s, CARD, rect, 12)
    draw.rect(s, color, (x, y, 5, h), border_radius=3)
    text(s, title, (x + 16, y + 10), 15, color, True)
    yy = y + 34
    for ln in lines:
        for row in wrap(ln, size, w - 30):
            text(s, row, (x + 16, yy), size, TEXT if not row.startswith("·") else MUTED)
            yy += size + 5
    return yy


def chips(s, x, y, labels, sel, color):
    rects = []
    for i, lab in enumerate(labels):
        r = chip(s, x, y, f"{i + 1}  {lab}", color, on=(i == sel), size=13)
        rects.append(r)
        x += r[2] + 10
    return rects


class PickMixin:
    """Keys 1..n and clicks on chips choose an option."""
    n_opts = 1

    def pick_enter(self):
        self.sel, self.chip_rects, self.t_sel = 0, [], 0.0

    def key(self, k):
        import pygame
        if pygame.K_1 <= k < pygame.K_1 + self.n_opts:
            self.sel, self.t_sel = k - pygame.K_1, self.t
            return True
        return False

    def click(self, pos, button):
        for i, r in enumerate(self.chip_rects):
            if inside(pos, r):
                self.sel, self.t_sel = i, self.t
                return True
        return False


# ============================================================ 1. title
class TitleSlide(Slide):
    deep = True
    hints = "Right arrow / Space: next slide   ·   F fullscreen   ·   Esc quit"
    STEPS = [("simulator data", "database", C1), ("train", "brain", VIOLET), ("held-out simulation", "eye", SKY),
             ("real Go2 over Wi-Fi", "dog", REAL), ("video + tape measure", "film", C2)]

    def draw(self, s):
        a = self.appear(0)
        text(s, "ENG 6010 · ARTIFICIAL INTELLIGENCE IN ROBOTICS · FINAL EXAM", (640, 70), 16, AMBER, True,
             anchor="center", alpha=int(255 * a))
        text(s, "Teaching a Unitree Go2 to Navigate", (640, 128), 54, TEXT, True, anchor="center", alpha=int(255 * a))
        text(s, "Q1: a DreamerV3 world model   ·   Q2: a vision-language-action model (SmolVLA)", (640, 186), 22,
             MUTED, anchor="center", alpha=int(255 * self.appear(0.3)))
        # the process, the same for both questions
        x0, y0, bw = 90, 250, 190
        for i, (lab, ic, col) in enumerate(self.STEPS):
            al = self.appear(0.5 + 0.25 * i)
            x = x0 + i * 225
            rrect(s, CARD, (x, y0, bw, 110), 14, alpha=int(255 * al))
            icon(s, ic, (x + bw / 2, y0 + 38), 40, col)
            text(s, lab, (x + bw / 2, y0 + 84), 15, TEXT, True, anchor="center", alpha=int(255 * al))
            if i < len(self.STEPS) - 1 and al > 0.5:
                arrow(s, FAINT, (x + bw + 6, y0 + 55), (x + 222, y0 + 55), 2, 8)
        # dot running along the pipeline
        k = (self.t * 0.35) % 1.0
        circle(s, AMBER, (x0 + 95 + k * 900, y0 + 128), 5)
        # the two questions, one line each
        al = self.appear(1.8)
        for i, (q, col, what, res) in enumerate([
                ("Q1", C1, "DreamerV3 learns goal reaching + obstacle avoidance from a LiDAR world model",
                 "98 % on held-out MuJoCo buildings  ·  14 / 16 real runs reached the goal"),
                ("Q2", C2, "SmolVLA walks to the object an instruction names (\"go to the blue bin\")",
                 "VLA alone missed on the real dog  ·  + YOLO-World guidance: 4 / 6 by tape")]):
            y = 420 + i * 120
            rrect(s, CARD, (90, y, 1100, 100), 14, alpha=int(255 * al))
            draw.rect(s, col, (90, y, 6, 100), border_radius=3)
            text(s, q, (120, y + 28), 34, col, True, alpha=int(255 * al))
            text(s, what, (200, y + 22), 18, TEXT, True, alpha=int(255 * al))
            text(s, res, (200, y + 56), 17, MUTED, alpha=int(255 * al))


# ============================================================ 2. Q1 process
class Q1ProcessSlide(Slide):
    kicker, title, kicker_color = "Q1 · DreamerV3 world model", "Data collection and training", C1
    hints = "Right: the world model's open-loop dream (imagined LiDAR) next to the real LiDAR"

    def enter(self):
        super().enter()
        self.clip = Clip(os.path.join(Q1, "media", "q1_dream_vs_real_sim.mp4"))

    def draw(self, s):
        # training_data/README.md, README sections 3-5 and 10.1
        steps = [("1  Random warm-up", "5,000 random velocity actions (vx, vy, wz) fill the replay buffer "
                  "before any learning: bumps, turns, wall hits", C1),
                 ("2  Closed-loop replay", "one update every 2 env steps on 16 sequences × 64 steps "
                  "(obs, action, reward, is_first, is_terminal); 60k steps x 3 seeds", C1),
                 ("3  Domain randomisation", "every reset: random boxes, cylinders, corridors, rooms + 3 houses, "
                  "random goals; lag, velocity noise, LiDAR dropout", C1),
                 ("4  Real-dog teleop", "24 drives on the Go2 (4,309 steps, 7.2 min) converted into replay episodes",
                  REAL)]
        for i, (t_, d, col) in enumerate(steps):
            al = self.appear(0.2 + 0.2 * i)
            if al <= 0:
                continue
            card(s, (60, 130 + i * 112, 470, 100), t_, [d], col, 14)
        # model strip
        al = self.appear(1.0)
        y = 130
        boxes = [("obs x_t", "36 LiDAR rays, goal ρ θ,\nvelocity, prev. action", MUTED),
                 ("RSSM", "h_t GRU 256 (deterministic)\nz_t 32 × 32 categorical", C1),
                 ("heads", "decoder, reward (two-hot),\ncontinue · symlog targets", VIOLET),
                 ("actor-critic", "trained in imagination,\nH = 15 steps", AMBER)]
        for i, (t_, d, col) in enumerate(boxes):
            x = 560 + i * 178
            rrect(s, CARD, (x, y, 164, 92), 12, alpha=int(255 * al))
            text(s, t_, (x + 82, y + 18), 15, col, True, anchor="center", alpha=int(255 * al))
            for j, ln in enumerate(d.split("\n")):
                text(s, ln, (x + 82, y + 46 + j * 18), 12, TEXT, anchor="center", alpha=int(255 * al))
            if i < 3:
                arrow(s, FAINT, (x + 166, y + 46), (x + 176, y + 46), 2, 6)
        self.clip.draw(s, self.t, (560, 250, 700, 380), "Dream vs reality: world-model LiDAR (open loop) vs real LiDAR, "
                       "MuJoCo held-out building", C1)


# ============================================================ 3. Q1 theory questions
class Q1TheorySlide(PickMixin, Slide):
    kicker, title, kicker_color = "Q1 · the three questions, answered by ablation", "Why DreamerV3 is built this way", C1
    hints = "1 latent   ·   2 symlog / two-hot   ·   3 imagination horizon   (keys or click)"
    n_opts = 3
    # results/ablations: README section 8 (2-D success at 25k env steps, seeds in brackets)
    OPTS = [
        ("h_t + categorical z_t", [("h + 32×32 categorical (main)", 82, C1, "3 seeds"),
                                   ("one Gaussian z, no h", 38, BAD, "2 seeds"),
                                   ("categorical z, no h", 48, AMBER, "2 seeds")],
         ["h_t (GRU) is deterministic memory: it carries what was seen many steps ago with a stable gradient through "
          "time; the policy needs it to remember obstacles that left the LiDAR's view.",
          "z_t as 32 categoricals can hold several futures at once (wall on the left OR on the right) without "
          "averaging them; a single Gaussian blurs the modes, its KL term fights the reconstruction, and it "
          "collapses: decoder loss 1.34 vs 0.56, KL 8 vs 1.8 nats.",
          "Result: only h + categorical z learns reliably in 25k steps (82 % vs 38-48 %)."]),
        ("symlog + two-hot", [("symlog + two-hot (main)", 82, C1, "3 seeds"),
                              ("two-hot, rewards × 100", 72, AMBER, "2 seeds"),
                              ("plain MSE", 32, BAD, "2 seeds"),
                              ("plain MSE, rewards × 100", 28, BAD, "2 seeds")],
         ["symlog(x) = sign(x)·ln(1+|x|) squashes large targets, so a 100× larger reward gives a ~5× larger "
          "target, not 100×, and the squared-error gradient stays small.",
          "Two-hot turns reward / value regression into classification over 255 bins; the cross-entropy gradient "
          "per logit is bounded by 1 whatever the reward's size.",
          "Measured: median gradient norm 5.3 (main) vs 1,689 with MSE × 100 (largest 323,251); MSE × 100 hit "
          "the clip on 59-94 % of updates."]),
        ("horizon H", [("H = 5", 78, AMBER, "0.33 s"), ("H = 15 (main)", 82, C1, "0.46 s"),
                       ("H = 50", 90, C1, "0.93 s"), ("H = 200", 0, BAD, "10.7 s")],
         ["The learned model drifts: its LiDAR error grows from 0.26 m at step 1 to 1.05 m at step 50, so "
          "imagined returns far ahead are fiction.",
          "The critic's λ-return bootstraps beyond the horizon: 15 steps (1.5 s) plus the value estimate already "
          "sees the long-term reward, without rolling out 1,000 steps.",
          "Cost grows with H (seconds per update on the right; H = 200 is 23× main) and the actor's gradient "
          "fades (0.014 at H = 200): no learning in the budget. H = 50 was better here, at 2× the cost."]),
    ]

    PLOTS = ["q1_ablation_latent_success.png", "q1_ablation_symlog_grads.png", "q1_ablation_horizon.png"]

    def enter(self):
        super().enter()
        self.pick_enter()
        self.plots = []
        for f in self.PLOTS:
            im = cv2.imread(os.path.join(Q1, "results", "plots", f))
            self.plots.append(None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB))

    def draw(self, s):
        self.chip_rects = chips(s, 60, 126, [o[0] for o in self.OPTS], self.sel, C1)
        name, items, ans = self.OPTS[self.sel]
        a = ease((self.t - self.t_sel) / 0.6)
        text(s, "2-D success after 25k env steps", (60, 186), 14, FAINT, True)
        bars(s, 60, 212, 560, items, appear=a)
        if self.sel == 2:
            text(s, "s / update", (566, 190), 12, FAINT)
        y = 186
        rrect(s, CARD, (650, 180, 570, 470), 14)
        text(s, "ANSWER", (672, 196), 13, C1, True)
        y = 224
        for p in ans:
            for row in wrap(p, 16, 530):
                text(s, row, (672, y), 16, TEXT)
                y += 22
            y += 12
        img = self.plots[self.sel]
        if img is not None:
            ih, iw = img.shape[:2]
            k = min(560 / iw, 230 / ih)
            blit_array(s, img, (60 + (560 - iw * k) / 2, 400, iw * k, ih * k))
        text(s, "Q1 README section 8 · results/runs/*/eval.csv · results/plots/", (60, 640), 12, FAINT)


# ============================================================ 4. Q1 results + videos
class Q1ResultsSlide(PickMixin, Slide):
    kicker, title, kicker_color = "Q1 · results", "Held-out simulation and the real Go2", C1
    hints = "1-4 choose the video   ·   simulation: never-seen buildings   ·   real: the dog's own camera"
    n_opts = 4
    VIDS = [("Sim: DreamerV3", "q1_mission_dreamer_csi_warehouse_ep8.mp4", C1),
            ("Sim: planner", "q1_mission_planner_csi_warehouse_ep8.mp4", BAD),
            ("Real: dog camera", "q1_real_dogcam_G2_try8.mp4", REAL),
            ("Real: 4 runs", "q1_real_G3.mp4", REAL)]

    def enter(self):
        super().enter()
        self.pick_enter()
        self.clips = [Clip(os.path.join(Q1, "media", f)) for _, f, _ in self.VIDS]

    def draw(self, s):
        a = self.appear(0.1)
        # results/eval_mujoco/*.json (60 episodes, 3 held-out buildings)
        text(s, "MuJoCo Go2, 3 held-out buildings, 60 episodes", (60, 128), 14, FAINT, True)
        bars(s, 60, 152, 520, [("random actions", 10, GRAY, ""), ("Phase 2 planner", 95, VIOLET, ""),
                               ("DreamerV3 seed 0", 98, C1, ""), ("DreamerV3 seed 1", 95, C1, ""),
                               ("DreamerV3 seed 2", 100, C1, "")], appear=a, label_w=170)
        text(s, "Harder set, 4-10 m routes", (60, 336), 14, FAINT, True)
        bars(s, 60, 360, 520, [("Phase 2 planner", 37, VIOLET, "no path"), ("DreamerV3 seed 0", 93, C1, "")],
             appear=self.appear(0.4), label_w=170)
        # real dog: README section 10.2, real/lab sheet
        al = self.appear(0.8)
        rrect(s, CARD, (60, 450, 520, 190), 14, alpha=int(255 * al))
        text(s, "REAL GO2 (sim-trained actor + safety layer)", (80, 466), 13, REAL, True)
        text(s, "14 / 16", (80, 494), 52, REAL, True)
        text(s, "runs within 0.35 m of the taped goal", (250, 506), 16, TEXT)
        text(s, "15 / 16 by odometry · 4 courses · 0 contacts", (250, 532), 14, MUTED)
        text(s, "world model on real LiDAR: 0.31 m error at step 1 (MuJoCo 0.26 m)", (80, 590), 14, MUTED)
        self.chip_rects = chips(s, 610, 126, [v[0] for v in self.VIDS], self.sel, C1)
        lab, _, col = self.VIDS[self.sel]
        self.clips[self.sel].draw(s, self.t - self.t_sel, (610, 170, 610, 450), lab, col)


# ============================================================ 5. Q2 task, model, data
class Q2ProcessSlide(Slide):
    kicker, title, kicker_color = "Q2 · VLA navigation", "Task, model and training data", C2
    hints = "Right: the simulator expert recording demonstrations (the training data)"

    def enter(self):
        super().enter()
        self.clip = Clip(os.path.join(Q2, "media", "expert_demos.mp4"))

    def draw(self, s):
        y = card(s, (60, 126, 520, 120), "TASK", ["\"go to the red box\": walk to the named object and stop in front "
                                                  "of it, among objects that share its colour or type.",
                                                  "· in: front camera + velocity + previous command + instruction · "
                                                  "out: vx, vy, wz at 10 Hz"], C2)
        card(s, (60, 256, 520, 130), "MODEL: SmolVLA (450 M, LeRobot 0.7.0)",
             ["SmolVLM2 vision-language backbone + flow-matching action expert, 50-step action chunks.",
              "· why: pretrained, small enough for a 12 GB GPU, continuous actions; NaVILA-style split: VLA "
              "picks the motion, Phase 2's LiDAR safety layer has the last word"], C2)
        # training_data/README.md, raw_real meta
        card(s, (60, 396, 520, 120), "DATA (training_data/)",
             ["Sim: 300 expert demos, 52,968 frames (88 min), 3 buildings + 4 test splits of 30 (held-out "
              "placements, phrasings, buildings).",
              "Real: 46 demos driven on the Go2 (35 train / 11 held out)."], C2)
        card(s, (60, 526, 520, 120), "TRAINING (results/train/)",
             ["CPU proof 1.5k steps -> GPU sim 20k steps (5.6 h) -> + real demos 4k -> vacuum relabelled 1k.",
              "· RTX 4000 Ada, batch 32, ~1 s / step"], C2)
        self.clip.draw(s, self.t, (610, 126, 610, 500), "Expert demonstrations in MuJoCo (front camera + top view)", C2)


# ============================================================ 6. Q2 simulation / offline
class Q2SimSlide(Slide):
    kicker, title, kicker_color = "Q2 · simulation and offline results", "Does the VLA read the instruction?", C2
    hints = "Right: SmolVLA in a held-out building (simulation)"

    def enter(self):
        super().enter()
        self.clip = Clip(os.path.join(Q2, "media", "vla_test_scene.mp4"))

    def draw(self, s):
        a = self.appear(0.1)
        # results/eval/sim2_*.json (CPU fine-tune, 1.5k steps)
        text(s, "Closed loop in MuJoCo, CPU fine-tune (1.5k steps)", (60, 128), 14, FAINT, True)
        bars(s, 60, 152, 540, [("expert, held-out buildings", 60, GRAY, ""),
                               ("SmolVLA, held-out buildings", 0, BAD, "0 / 20"),
                               ("SmolVLA, new placements", 10, C2, "1 / 10"),
                               ("SmolVLA, new phrasings", 10, C2, "1 / 10")], appear=a, label_w=230)
        para(s, "Blank or shuffled instruction: also 0 %, so the short fine-tune had not learned to use the language.",
             60, 292, 540, 13, MUTED)
        # results/eval/offline_actions_real_test_*.json (11 held-out real demos)
        text(s, "Offline, 11 held-out REAL demos: turn direction right", (60, 336), 14, FAINT, True)
        bars(s, 60, 360, 540, [("sim only (GPU 20k)", 47, GRAY, ""), ("sim + real v2", 69, C2, ""),
                               ("sim + real v3", 72, C2, ""), ("repeat previous command", 78, VIOLET, "baseline")],
             appear=self.appear(0.4), label_w=230)
        al = self.appear(0.8)
        rrect(s, CARD, (60, 510, 540, 130), 14, alpha=int(255 * al))
        text(s, "LESSON: THE COPYCAT PROBLEM", (80, 524), 13, BAD, True)
        para(s, "The previous command is part of the input, and copying it scores better than any model. The VLA "
                "leans on it instead of the image, so it keeps doing what it was doing.", 80, 550, 500, 15, TEXT)
        self.clip.draw(s, self.t, (630, 126, 590, 500), "SmolVLA closed loop, held-out building (simulation)", C2)


# ============================================================ 7. Q2 real dog
class Q2RealSlide(Slide):
    kicker, title, kicker_color = "Q2 · the real Go2", "What broke, what fixed it, and the result", C2
    hints = "Video: the six Part B runs at 2x, with the operator window (camera, detections, VLA plan, commands)"

    def enter(self):
        super().enter()
        self.clip = Clip(os.path.join(Q2, "results", "deploy", "partb_sim_real_v3_det.mp4"), start_s=6.2)   # skip the opening cards

    def draw(self, s):
        # results/deploy/NOTES.md
        fixes = [("Action frame", "Wi-Fi velocity is already body frame; demos were rotated twice -> fixed, retrained"),
                 ("Gait dead zone", "the Go2 does not walk below ~0.16 m/s -> speed floor 0.26 m/s"),
                 ("Ghost LiDAR points", "points at 0.53-0.58 m blocked the safety layer -> 0.50 m ceiling"),
                 ("VLA alone", "walked past the backpack, overshot the red box -> add a detector")]
        y = 126
        for i, (t_, d) in enumerate(fixes):
            al = self.appear(0.1 + 0.15 * i)
            rrect(s, CARD, (60, y, 520, 58), 10, alpha=int(255 * al))
            text(s, t_, (76, y + 8), 14, BAD, True, alpha=int(255 * al))
            text(s, d, (76, y + 32), 12, TEXT, alpha=int(255 * al))
            y += 66
        al = self.appear(0.8)
        rrect(s, CARD, (60, 396, 520, 92), 10, alpha=int(255 * al))
        text(s, "DETECTOR-GUIDED VLA", (76, 406), 13, REAL, True)
        para(s, "YOLO-World (from the dog's Phase 2 repo) finds the named object; its bearing steers, LiDAR says "
                "arrived. When it does not see it, the VLA drives.", 76, 428, 490, 13, TEXT)
        # real/lab_sheet_s1.csv, tag sim_real_v3_det
        text(s, "Part B by tape (nose within 0.75 m)", (60, 504), 14, FAINT, True)
        bars(s, 60, 528, 520, [("black backpack", 2, REAL, ""), ("blue bin", 2, REAL, ""),
                               ("red box", 0, BAD, "")], vmax=2, unit="/2", label_w=150,
             appear=self.appear(1.0))
        text(s, "4 / 6", (520, 640), 26, REAL, True, anchor="topright")
        self.clip.draw(s, self.t, (610, 126, 610, 500), "partb_sim_real_v3_det.mp4: all six real runs", REAL)


# ============================================================ 8. conclusions
class ClosingSlide(Slide):
    kicker, title = "Conclusions", "What worked, what did not, what next"
    hints = "Repo: github.com/CDJ7/ENG6010 / Final_Exam  ·  Word report: Final_Exam/report/"

    def draw(self, s):
        cols = [("Q1 · DreamerV3", C1, ["Worked: a world model trained in a 2-D twin drove MuJoCo (98 %) and the "
                                       "real dog (14 / 16) with no retraining.",
                                       "The three design choices each measurably matter: categorical latent, "
                                       "symlog / two-hot, short horizon.",
                                       "Next: more real data for the world model; longer training at H = 50."]),
                ("Q2 · SmolVLA", C2, ["Worked: the full pipeline, sim -> real data -> GPU fine-tune -> real dog, "
                                     "with a live operator view.",
                                     "Did not: the VLA alone did not ground the instruction (copycat); the "
                                     "detector made the real runs work (4 / 6).",
                                     "Next: far more real demos, DAgger corrections, drop the previous command "
                                     "from the input, evaluate the GPU models in simulation."])]
        for i, (t_, col, items) in enumerate(cols):
            x = 60 + i * 590
            al = self.appear(0.2 + 0.3 * i)
            rrect(s, CARD, (x, 130, 570, 400), 16, alpha=int(255 * al))
            draw.rect(s, col, (x, 130, 6, 400), border_radius=3)
            text(s, t_, (x + 26, 150), 24, col, True, alpha=int(255 * al))
            y = 200
            for it in items:
                for row in wrap(it, 17, 510):
                    text(s, row, (x + 26, y), 17, TEXT, alpha=int(255 * al))
                    y += 24
                y += 18
        al = self.appear(1.0)
        text(s, "Lesson from both: the real dog found bugs no simulation showed (action frame, gait dead zone, "
                "LiDAR ghosts).", (640, 570), 17, AMBER, True, anchor="center", alpha=int(255 * al))
        text(s, "Every number on these slides comes from a file in the repo, named in the README.", (640, 604), 15,
             MUTED, anchor="center", alpha=int(255 * al))


SLIDES = [TitleSlide, Q1ProcessSlide, Q1TheorySlide, Q1ResultsSlide, Q2ProcessSlide, Q2SimSlide, Q2RealSlide,
          ClosingSlide]
