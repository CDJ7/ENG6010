"""
slides_closing.py - the takeaway: where each paper plugs into my Go2
crime-scene dog (what is built today vs what each paper would add).
"""

from engine import *  # noqa: F401,F403
from engine import Slide
from slides_overview import ARTICLES

LAYERS = [
    ("Operator", "\"Search the living room. Don't step in the blood.\"", None, TEXT,
     "the person", "Today I drive with keyboard teleop or pick a zone/mission from fixed options.",
     "The top of the stack: a request in plain language."),
    ("Choose safe commands", "an LLM writes SportClient calls", 0, ARTICLES[0]["color"],
     "next step", "Today: a fixed table (chair → Sit, person → Hello, bottle → Content) with speed caps.",
     "Gorilla: let an LLM pick the calls, but check each one against the real Go2 API and my allow-list."),
    ("Write the search goal", "the reward for evidence search", 2, ARTICLES[2]["color"],
     "built by hand", "Today: 8 hand-tuned reward terms in q3_env.yaml; each change means retraining PPO.",
     "Language to Rewards: an LLM edits the reward from a sentence, an optimiser re-plans in seconds."),
    ("Map: where to go, what to avoid", "A* on a 5 cm grid + floor stains to avoid", 1, ARTICLES[1]["color"],
     "built", "Today: A* + pure pursuit (robot radius 0.24 m); Q3 penalises stepping in stains.",
     "VoxPoser: an LLM writes the 'go here / avoid that' maps from the instruction; replan as things move."),
    ("Walk", "learned locomotion policy, 50 Hz", 3, ARTICLES[3]["color"],
     "built (borrowed)", "Today: the simulator's pretrained Go2 policy (ONNX): velocity in, joint targets out.",
     "Kine2Go: open Go2 motion data (800 trajectories) to train or improve exactly this layer."),
    ("Motors", "12 joints, PD control (kp 20, kd 0.5)", None, GRAY,
     "built", "MuJoCo Go2 in sim; SportClient.Move on the real dog.", "The bottom of the stack."),
]


class Go2StackSlide(Slide):
    kicker, title = "Takeaway", "Where each paper plugs into my Go2 crime-scene dog"
    hints = "Click a layer (or ↑ / ↓) for details   ·   Esc to quit"

    def enter(self):
        super().enter()
        self.sel = 1

    def key(self, k):
        if k == pygame.K_UP:
            self.sel = (self.sel - 1) % len(LAYERS)
        elif k == pygame.K_DOWN:
            self.sel = (self.sel + 1) % len(LAYERS)
        else:
            return False
        return True

    def click(self, pos, button):
        for i in range(len(LAYERS)):
            if inside(pos, (60, 140 + i * 64, 700, 56)):
                self.sel = i
                return True
        return False

    def draw(self, s):
        for i, (name, sub, art, col, status, _, _) in enumerate(LAYERS):
            y = 140 + i * 64
            a = self.appear(0.1 * i)
            on = i == self.sel
            rrect(s, CARD2 if on else CARD, (60, y, 700, 56), 12, alpha=int(255 * a))
            if on:
                draw.rect(s, col, (60, y, 700, 56), 2, border_radius=12)
            draw.rect(s, col, (60, y, 8, 56), border_radius=4)
            text(s, name, (84, y + 8), 17, TEXT, True)
            text(s, sub, (84, y + 32), 13, MUTED)
            if art is not None:
                chip(s, 560, y + 14, ARTICLES[art]["short"], col, True, 12)
            st_col = GREEN if status.startswith("built") else (MUTED if status == "the person" else AMBER)
            text(s, status, (746, y + 20), 12, st_col, True, anchor="topright")
            if i < len(LAYERS) - 1:
                arrow(s, FAINT, (410, y + 56), (410, y + 64), 2, 5)
        # pulse travelling down the stack
        f = (self.t * 0.35) % 1.0
        circle(s, AMBER, (40, 150 + f * 360), 5)
        # detail panel
        name, sub, art, col, status, today, paper = LAYERS[self.sel]
        rrect(s, CARD, (790, 140, 430, 376), 18)
        text(s, name.upper(), (812, 156), 13, col, True)
        text(s, "IN MY PROJECT TODAY", (812, 190), 11, FAINT, True)
        y = para(s, today, 812, 210, 386, 16, TEXT)
        text(s, "WHAT THE PAPER ADDS" if art is not None else "ROLE", (812, y + 20), 11, FAINT, True)
        para(s, paper, 812, y + 40, 386, 16, col if art is not None else MUTED)
        # the one-line takeaway
        rrect(s, BG_DEEP, (60, 534, 1160, 122), 18)
        text(s, "Let the LLM say what to do.", (640, 548), 30, TEXT, True, anchor="midtop")
        text(s, "Let something grounded do it: docs, maps, physics, real motion data.", (640, 594), 22, TEAL,
             True, anchor="midtop")
        text(s, "My dog already has the grounded layers; these papers show how to put language on top.",
             (640, 630), 14, MUTED, anchor="midtop")
