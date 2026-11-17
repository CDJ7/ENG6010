"""
slides_overview.py - title slide: four bridges from words to motors, and where
each one fits my Go2 crime-scene dog.
"""

import numpy as np

from engine import *  # noqa: F401,F403
from engine import Slide

# One colour per article, used on every slide
C1, C2, C3, C4 = SKY, AMBER, VIOLET, TEAL
ARTICLES = [
    dict(n=1, name="Gorilla", short="Gorilla", who="Patil et al., 2023 · UC Berkeley", color=C1, icon="search",
         layer="API call"),
    dict(n=2, name="VoxPoser", short="VoxPoser", who="Huang et al., CoRL 2023 · Stanford", color=C2, icon="map",
         layer="3D value map"),
    dict(n=3, name="Language to Rewards", short="L2R", who="Yu et al., 2023 · Google DeepMind", color=C3,
         icon="sliders", layer="reward function"),
    dict(n=4, name="Kine2Go", short="Kine2Go", who="Pałucki et al., 2026 · Univ. of Warsaw", color=C4, icon="dog",
         layer="motion data"),
]


# ============================================================ 1. title: words fall, motors move
class TitleSlide(Slide):
    deep = True
    hints = "Click a band to see which paper it is   ·   → next slide"
    PHRASE = "open the top drawer and watch out for the vase"
    BANDS = [(260, "API call", C1, "Gorilla: the LLM picks a real tool and calls it correctly",
              "an LLM that only sends real, safe SportClient calls"),
             (340, "3D value map", C2, "VoxPoser: the LLM's code paints where to go and what to avoid",
              "plan around blood stains and furniture"),
             (420, "reward function", C3, "Language to Rewards: the LLM writes the goal, an optimiser moves",
              "my evidence-search reward, edited by talking"),
             (500, "motion data", C4, "Kine2Go: states + motor actions that train low-level control",
              "the data behind the dog's walking policy")]

    def enter(self):
        super().enter()
        self.rng = np.random.default_rng(3)
        self.letters, self.spawn, self.pulses, self.sel = [], 0.0, [], None

    def click(self, pos, button):
        for i, (y, *_r) in enumerate(self.BANDS):
            if 60 <= pos[0] <= 1220 and y <= pos[1] <= y + 64:
                self.sel = None if self.sel == i else i
                return True
        return False

    def update(self, dt):
        super().update(dt)
        self.spawn += dt
        while self.spawn > 0.12:
            self.spawn -= 0.12
            ch = self.PHRASE[int(self.t * 8) % len(self.PHRASE)]
            if ch != " ":
                self.letters.append([self.rng.uniform(260, 800), 232.0, ch, self.rng.uniform(70, 120)])
        for l in self.letters:
            l[1] += l[3] * dt
        for l in [l for l in self.letters if l[1] > 584]:
            self.pulses.append([l[0], self.t])
        self.letters = [l for l in self.letters if l[1] <= 584]
        self.pulses = [p for p in self.pulses if self.t - p[1] < 2.5]

    def draw(self, s):
        a = self.appear(0)
        text(s, "ENG 6010 · ARTIFICIAL INTELLIGENCE IN ROBOTICS · READING 7", (640, 70), 16, AMBER, True,
             anchor="center", alpha=int(255 * a))
        text(s, "From Words to Motors", (640, 128), 60, TEXT, True, anchor="center", alpha=int(255 * a))
        text(s, "four papers, four bridges, and where each fits my Go2 crime-scene dog", (640, 186), 22, MUTED,
             anchor="center", alpha=int(255 * self.appear(0.3)))
        for i, (y, lab, col, _, mine) in enumerate(self.BANDS):
            rrect(s, col, (60, y, 1160, 64), 14, alpha=60 if self.sel == i else 26)
            text(s, lab.upper(), (82, y + 14), 15, col, True)
            text(s, ARTICLES[i]["name"], (82, y + 36), 14, MUTED)
            text(s, "MY GO2", (840, y + 14), 11, FAINT, True)
            text(s, mine, (840, y + 32), 14, TEXT)
        for x, y, ch, _ in self.letters:
            band = max([i for i, (by, *_r) in enumerate(self.BANDS) if y >= by] or [-1])
            col = TEXT if band < 0 else self.BANDS[band][2]
            text(s, ch, (x, y), 20, col, True, mono=True, anchor="center")
        # the "motor" waveform: every arriving letter becomes a decaying wiggle
        xs = np.linspace(60, 1220, 240)
        ys = np.zeros_like(xs)
        for px, t0 in self.pulses:
            age = self.t - t0
            ys += 14 * np.exp(-age * 2.2) * np.exp(-((xs - px) / 26) ** 2) * np.sin(age * 18 + (xs - px) / 9)
        pts = np.stack([xs, 628 + ys], 1)
        draw.lines(s, AMBER, False, pts, 2)
        text(s, "MOTOR COMMANDS", (1220, 600), 12, FAINT, True, anchor="topright")
        text(s, "WORDS", (60, 222), 12, FAINT, True, anchor="bottomleft")
        if self.sel is not None:
            y, lab, col, msg, _ = self.BANDS[self.sel]
            bubble(s, 640, y - 64, 520, [msg], col, 15, tail=(700, y + 10))
