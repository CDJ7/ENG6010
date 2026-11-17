"""
slides_kine2go.py - Article 4 (Kine2Go): an animated assembly line (with the
link to my Go2's learned walking policy) and the reward kernels with sliders.
"""

import math
import os
import sys

import numpy as np

from engine import *  # noqa: F401,F403
from engine import Slide

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from demos import kine2go_demo as K  # noqa: E402

C4 = TEAL
LEG_COLORS = {"FL": TEAL, "FR": SKY, "RL": AMBER, "RR": PINK}
SRC_COLORS = {"dog": AMBER, "wolf": LAV, "horse": PINK, "solo8": SKY}


def mini_go2(s, origin, scale, joints, color, pitch=0.0, offset=None):
    """Side view of the Go2 from a joints dict {leg: (hip, knee)}."""
    ox, oy = origin
    go = K.GO2
    half = go["body"] / 2
    hy = oy - go["stand"] * scale
    ca, sa = math.cos(pitch), math.sin(pitch)
    hips = {}
    for leg, hx in (("FL", half), ("FR", half), ("RL", -half), ("RR", -half)):
        hips[leg] = (ox + hx * ca * scale, hy - hx * sa * scale)
    thick_line(s, color, hips["RL"], hips["FL"], 12)
    circle(s, color, (hips["FL"][0] + 16 * ca, hips["FL"][1] - 16 * sa - 6), 9)
    for leg in ("FR", "RR", "FL", "RL"):
        hip, knee = joints[leg]
        if offset:
            hip, knee = hip + offset, knee + offset * 0.8
        (kx, kz), (fx, fz) = K.fk_2link(hip + pitch, knee, go["thigh"], go["calf"])
        h = hips[leg]
        far = leg in ("FR", "RR")
        col = tuple(int(c * (0.5 if far else 1.0)) for c in LEG_COLORS[leg])
        kp = (h[0] + kx * scale, h[1] - kz * scale)
        fp = (h[0] + fx * scale, h[1] - fz * scale)
        thick_line(s, col, h, kp, 6)
        thick_line(s, col, kp, fp, 5)
        circle(s, col, fp, 4)


# ============================================================ 13. idea: assembly line
class KineIdeaSlide(Slide):
    kicker, title = "Article 4 · Kine2Go", "A factory that turns animal motion into robot training data"
    kicker_color = C4
    hints = "Click a station to explain it   ·   + / −: belt speed   ·   → next: the imitation reward"
    STATIONS = [("horse", "Mocap clips", "40 source motions: 15 dog, 7 wolf, 12 horse clips and 6 Solo8 "
                                         "robot motions (walk, trot, pace, canter, turns, sideways)."),
                ("cogs", "Retarget", "Scale each clip to the Go2's legs and solve inverse kinematics for its "
                                     "12 joints, inside the joint limits."),
                ("brain", "RL gym", "Train one PPO policy per motion in simulation to imitate it with the "
                                    "reward on the next slide. Falls end the episode."),
                ("route", "Rollouts", "Run each trained policy 20 times from random headings, logging "
                                      "states and motor actions at every step."),
                ("database", "Dataset", "40 policies × 20 rollouts = 800 trajectories of states + actions, "
                                        "ready to train world models or new policies.")]
    XS = [150, 395, 640, 885, 1130]

    def enter(self):
        super().enter()
        self.speed, self.sel = 1.0, None
        self.clock = 0.0
        rng = np.random.default_rng(1)
        kinds = ["dog"] * 15 + ["wolf"] * 7 + ["horse"] * 12 + ["solo8"] * 6
        rng.shuffle(kinds)
        self.tokens = kinds

    def key(self, k):
        if k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.speed = min(4.0, self.speed * 1.5)
        elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed = max(0.25, self.speed / 1.5)
        else:
            return False
        return True

    def click(self, pos, button):
        for i, x in enumerate(self.XS):
            if inside(pos, (x - 90, 220, 180, 150)):
                self.sel = None if self.sel == i else i
                return True
        return False

    def update(self, dt):
        super().update(dt)
        self.clock += dt * self.speed
        cycle = 40 * 1.6 + (self.XS[4] - 60) / 90 + 4.0      # all 40 clips through, then a short pause
        if self.clock > cycle:
            self.clock = 0.0                                   # start the factory again

    def draw(self, s):
        belt_y = 410
        draw.rect(s, GRID, (60, belt_y, 1160, 12), border_radius=6)
        for k in range(30):
            x = 60 + ((k * 40 + self.clock * 50) % 1160)
            draw.line(s, FAINT, (x, belt_y), (x - 6, belt_y + 12), 2)
        for i, (ic, lab, _) in enumerate(self.STATIONS):
            x = self.XS[i]
            on = self.sel == i
            rrect(s, CARD2 if on else CARD, (x - 90, 220, 180, 150), 16)
            if on:
                draw.rect(s, C4, (x - 90, 220, 180, 150), 2, border_radius=16)
            icon(s, ic, (x, 268), 56, C4)
            text(s, lab, (x, 312), 17, TEXT, True, anchor="midtop")
            draw.rect(s, CARD, (x - 30, 370, 60, 40))           # pillar to the belt
        # tokens: one per source clip, released one after another
        period = 1.6
        n_out = 0
        released = int(self.clock / period) + 1
        for j in range(min(released, 40)):
            age = self.clock - j * period
            x = 60 + age * 90
            kind = self.tokens[j]
            col = SRC_COLORS[kind]
            if x < self.XS[2]:                                   # a clip (before training)
                if x < self.XS[1]:
                    circle(s, col, (x, belt_y - 12), 10)
                else:                                            # retargeted: becomes a Go2-shaped square
                    rrect(s, col, (x - 10, belt_y - 22, 20, 20), 4)
            elif x < self.XS[3]:                                 # a policy (brain dot)
                circle(s, col, (x, belt_y - 12), 12)
                circle(s, BG, (x, belt_y - 12), 5)
            elif x < self.XS[4]:                                 # 20 rollouts fan out
                f = (x - self.XS[3]) / (self.XS[4] - self.XS[3])
                for r in range(20):
                    a = r / 20 * 2 * math.pi
                    circle(s, col, (x + math.cos(a) * 22 * f, belt_y - 30 + math.sin(a) * 22 * f), 3)
            else:
                n_out += 1
        # the dataset bin fills up
        total = n_out * 20
        rrect(s, CARD, (1060, 450, 160, 140), 14)
        fill = total / 800
        draw.rect(s, mix(CARD, C4, 0.6), (1066, 584 - 128 * fill, 148, 128 * fill), border_radius=10)
        text(s, f"{total}", (1140, 500), 30, TEXT, True, anchor="center")
        text(s, "of 800 trajectories", (1140, 532), 12, MUTED, anchor="center")
        # legend
        for k, (kind, n) in enumerate([("dog", 15), ("wolf", 7), ("horse", 12), ("solo8", 6)]):
            x = 60 + k * 170
            circle(s, SRC_COLORS[kind], (x + 8, 160), 7)
            text(s, f"{kind} ×{n}", (x + 22, 151), 15, TEXT)
        text(s, f"belt speed ×{self.speed:.2g}", (1220, 151), 14, FAINT, anchor="topright")
        text(s, "circle = clip · square = retargeted · ring = trained policy · spray = 20 rollouts",
             (60, 182), 13, FAINT)
        rrect(s, CARD, (60, 450, 470, 206), 16)
        if self.sel is not None:
            text(s, self.STATIONS[self.sel][1].upper(), (82, 466), 12, C4, True)
            para(s, self.STATIONS[self.sel][2], 82, 490, 426, 15, TEXT)
        else:
            text(s, "WHY", (82, 466), 12, C4, True)
            para(s, "Real robot data is slow, expensive and risky to collect. Kine2Go is an open Go2 "
                    "dataset made in simulation: varied, physically valid motion with the motor actions "
                    "that produced it. No LLM: this is the bottom layer. (Click a station.)",
                 82, 490, 426, 15, TEXT)
        rrect(s, CARD2, (548, 450, 492, 206), 16)
        text(s, "MY GO2", (570, 466), 12, C4, True)
        para(s, "My MuJoCo Go2 walks with a learned policy (\"MoE Rough\", ONNX): velocity command in, "
                "joint targets out at 50 Hz, PD control (kp 20, kd 0.5). unitree_rl_gym had no pretrained "
                "Go2 policy, so I borrowed the simulator's. Kine2Go-style data is how such a policy is "
                "trained or improved. My Q2 dataset logs the same kind of signals: 36 runs, 17,123 frames, "
                "IMU, joints and foot contacts at 50 Hz.", 570, 490, 452, 14, TEXT)


# ============================================================ 15. reward kernels
class KineRewardSlide(Slide):
    kicker, title = "Article 4 · Kine2Go · the imitation reward", "Each error is squashed by exp(−k·e²)"
    kicker_color = C4
    hints = "Drag the sliders (or Tab + ↑/↓)   ·   past 1 m or 90° the episode ends, as in the paper (Table 3)"
    TERMS = [  # key, label, unit, slider max, to-SI, kernel, weight, how many copies are summed
        ("q", "joint angle error", "°", 40, math.radians, K.KERNELS["q"], K.WEIGHTS["q"], 12),
        ("qdot", "joint speed error", "rad/s", 8, float, K.KERNELS["qdot"], K.WEIGHTS["qdot"], 12),
        ("ee", "foot position error", "cm", 20, lambda v: v / 100, K.KERNELS["ee"], K.WEIGHTS["ee"], 4),
        ("pos", "body position error", "cm", 120, lambda v: v / 100, K.KERNELS["pos"], K.WEIGHTS["pose"], 1),
        ("rot", "body tilt error", "°", 100, math.radians, K.KERNELS["rot"], K.WEIGHTS["pose"], 1),
        ("vel", "body speed error", "m/s", 2, float, K.KERNELS["vel"], K.WEIGHTS["vel"], 1),
    ]

    def enter(self):
        super().enter()
        self.vals = [5.0, 1.0, 2.0, 10.0, 8.0, 0.2]
        self.sel, self.drag = 0, None

    def srect(self, i):
        return 84, 180 + i * 72, 260

    def key(self, k):
        if k == pygame.K_TAB:
            self.sel = (self.sel + 1) % 6
        elif k in (pygame.K_UP, pygame.K_DOWN):
            mx = self.TERMS[self.sel][3]
            d = mx / 40 * (1 if k == pygame.K_UP else -1)
            self.vals[self.sel] = float(np.clip(self.vals[self.sel] + d, 0, mx))
        else:
            return False
        return True

    def click(self, pos, button):
        for i in range(6):
            x, y, w = self.srect(i)
            if inside(pos, (x - 10, y + 10, w + 20, 34)):
                self.sel, self.drag = i, i
                self.motion(pos, (1, 0, 0))
                return True
        return False

    def release(self, pos):
        self.drag = None

    def motion(self, pos, buttons):
        if self.drag is not None:
            x, y, w = self.srect(self.drag)
            self.vals[self.drag] = float(np.clip((pos[0] - x) / w, 0, 1) * self.TERMS[self.drag][3])

    def term_r(self, i, v=None):
        key, _, _, _, si, kk, _, n = self.TERMS[i]
        e = si(self.vals[i] if v is None else v)
        return math.exp(-kk * n * e * e)

    def draw(self, s):
        rrect(s, CARD, (60, 140, 310, 516), 18)
        text(s, "TRACKING ERRORS", (84, 154), 12, C4, True)
        for i, (key, lab, unit, mx, *_r) in enumerate(self.TERMS):
            x, y, w = self.srect(i)
            slider(s, x, y, w, self.vals[i], 0, mx, lab, C4, self.sel == i, "{:.1f} " + unit)
        # ---- small multiples: one kernel curve per term
        for i, (key, lab, unit, mx, si, kk, wt, n) in enumerate(self.TERMS):
            cx0, cy0 = 390 + (i % 3) * 196, 140 + (i // 3) * 200
            rrect(s, CARD, (cx0, cy0, 184, 188), 14)
            text(s, f"r_{key} · w = {wt:g}", (cx0 + 12, cy0 + 10), 13, C4 if i == self.sel else TEXT, True)
            text(s, f"k = {kk:g}", (cx0 + 172, cy0 + 12), 11, FAINT, anchor="topright")
            px0, py0, pw, ph = cx0 + 14, cy0 + 40, 156, 110
            draw.line(s, GRID, (px0, py0 + ph), (px0 + pw, py0 + ph), 1)
            draw.line(s, GRID, (px0, py0), (px0, py0 + ph), 1)
            pts = [(px0 + pw * j / 60, py0 + ph * (1 - self.term_r(i, mx * j / 60))) for j in range(61)]
            draw.lines(s, C4, False, pts, 2)
            v = self.vals[i]
            r = self.term_r(i)
            mxp = (px0 + pw * v / mx, py0 + ph * (1 - r))
            draw.line(s, FAINT, (mxp[0], py0 + ph), mxp, 1)
            circle(s, AMBER, mxp, 6)
            text(s, f"{r:.2f}", (cx0 + 172, cy0 + 158), 15, AMBER, True, anchor="topright")
            text(s, f"0 … {mx} {unit}", (cx0 + 14, cy0 + 162), 11, FAINT)
        # ---- total + robot
        r = [self.term_r(i) for i in range(6)]
        total = (K.WEIGHTS["q"] * r[0] + K.WEIGHTS["qdot"] * r[1] + K.WEIGHTS["ee"] * r[2]
                 + K.WEIGHTS["pose"] * (r[3] + r[4]) + K.WEIGHTS["vel"] * (r[5] + 1.0))
        x0 = 390
        rrect(s, CARD, (x0, 540, 576, 116), 14)
        text(s, "TOTAL REWARD (Eq. 1, angular-speed term held at 1)", (x0 + 16, 552), 12, C4, True)
        parts = [(K.WEIGHTS["q"] * r[0], TEAL), (K.WEIGHTS["qdot"] * r[1], SKY), (K.WEIGHTS["ee"] * r[2], LAV),
                 (K.WEIGHTS["pose"] * (r[3] + r[4]), AMBER), (K.WEIGHTS["vel"] * (r[5] + 1), PINK)]
        xx = x0 + 16
        for v, col in parts:
            w = 470 * v / K.MAX_REWARD
            draw.rect(s, col, (xx, 580, max(0, w - 2), 26), border_radius=4)
            xx += w
        draw.rect(s, GRID, (x0 + 16, 580, 470, 26), 1, border_radius=4)
        text(s, f"{total / K.MAX_REWARD:.0%}", (x0 + 560, 580), 22, TEXT, True, anchor="topright")
        text(s, "joints · joint speed · feet · pose · velocity", (x0 + 16, 616), 12, FAINT)
        terminated = self.vals[3] >= 100 or self.vals[4] >= 90
        # robot reacting to the errors
        rrect(s, CARD, (984, 140, 236, 516), 18)
        text(s, "THE ROBOT", (1004, 154), 12, C4, True)
        f = int(self.t * 40) % 60
        rt = getattr(self, "_rt", None) or K.retarget("trot", "dog", 60)
        self._rt = rt
        wob = math.radians(self.vals[0]) * math.sin(self.t * 9)
        pitch = math.radians(self.vals[4]) * (1 if not terminated else 1)
        with sublayer(s, (984, 170, 236, 300)) as L:
            gx = 1102 + min(self.vals[3], 120) * 0.6
            draw.line(L, GRID, (994, 420), (1210, 420), 2)
            draw.line(L, mix(CARD, C4, 0.5), (1102, 300), (1102, 440), 1)
            mini_go2(L, (gx, 420), 260, rt["joints"][f], CORAL if terminated else (230, 234, 242),
                     pitch=pitch, offset=wob)
        text(s, "thin line = reference body position", (1102, 470), 11, FAINT, anchor="midtop")
        if terminated:
            rrect(s, CORAL, (1000, 500, 204, 70), 12)
            para(s, "EPISODE ENDS: fell or drifted too far", 1012, 508, 184, 14, BG, True)
        else:
            para(s, "Errors shrink each term smoothly; the policy is pulled back towards the reference.",
                 1004, 500, 200, 13, MUTED)
        para(s, "My Q3 does the same: 25 steps (5 s) of bumping ends the episode as a failure.",
             1004, 588, 200, 13, TEAL)
