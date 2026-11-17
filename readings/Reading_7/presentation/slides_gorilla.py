"""
slides_gorilla.py - Article 1 (Gorilla) in one slide, applied to the Go2:
an LLM that commands the dog must only call real SportClient functions, so
its output is checked against an API database the way Gorilla's AST check does.
"""

import ast

from engine import *  # noqa: F401,F403
from engine import Slide

C1 = SKY
CODE_TXT = (220, 227, 239)

# The Go2 "API database": SportClient calls used by my go2_stream code (Phase 1),
# with the teleop speed caps from go2_stream/config.yaml.
GO2_API = {
    "Move": dict(doc="walk: Move(vx, vy, vyaw)", limits=(0.4, 0.3, 0.8)),
    "StopMove": dict(doc="stop walking"),
    "StandUp": dict(doc="stand up"),
    "StandDown": dict(doc="lie down"),
    "BalanceStand": dict(doc="balanced stand"),
    "Sit": dict(doc="sit"),
    "RiseSit": dict(doc="get up from sitting"),
    "Hello": dict(doc="wave a paw"),
    "Stretch": dict(doc="stretch"),
    "Content": dict(doc="happy wiggle"),
}
# Real SDK calls that my project does not allow (behaviors.yaml: only sit, hello, stretch, content)
BLOCKED = {"Damp": "motors go limp: the dog collapses", "FrontFlip": "no flips, jumps or handstands"}

REQUESTS = [
    ("Sit down.", "Sit", ["sport.Sit()", "sport.SitDown()", "sport.StandDown()"]),
    ("Walk forward slowly.", "Move", ["sport.Move(0.2, 0.0, 0.0)", "sport.Move(2.0, 0.0, 0.0)", "sport.Forward(0.2)"]),
    ("Stop!", "StopMove", ["sport.StopMove()", "sport.Stop()", "sport.Damp()"]),
    ("Do a trick for the class.", "Hello", ["sport.Hello()", "sport.FrontFlip()", "sport.Dance99()"]),
]
VERDICT = {"correct": GREEN, "wrong API": AMBER, "hallucination": CORAL, "blocked": PINK}


def check(code, wanted):
    """Gorilla-style check of one generated call. Returns (verdict, list of (step, ok, note))."""
    steps = []
    try:
        call = ast.parse(code).body[0].value
        name = call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id
        args = [a.value for a in call.args]
        steps.append(("parse into a syntax tree", True, f"{name}({', '.join(map(str, args))})"))
    except Exception:
        return "hallucination", [("parse into a syntax tree", False, "not valid code")]
    if name in BLOCKED:
        steps.append(("exists in the Go2 SDK?", True, "yes"))
        steps.append(("on my allow-list?", False, BLOCKED[name]))
        return "blocked", steps
    if name not in GO2_API:
        steps.append(("exists in the Go2 SDK?", False, f"no '{name}' in the API database"))
        return "hallucination", steps
    steps.append(("exists in the Go2 SDK?", True, GO2_API[name]["doc"]))
    if name != wanted:
        steps.append(("right call for this request?", False, f"real, but it will: {GO2_API[name]['doc']}"))
        return "wrong API", steps
    steps.append(("right call for this request?", True, "yes"))
    lim = GO2_API[name].get("limits")
    if lim:
        over = [i for i, (a, m) in enumerate(zip(args, lim)) if abs(a) > m]
        if over:
            i = over[0]
            steps.append(("inside the speed caps?", False, f"{args[i]} m/s > cap {lim[i]} (config.yaml)"))
            return "blocked", steps
        steps.append(("inside the speed caps?", True, "within 0.4 / 0.3 / 0.8"))
    return "correct", steps


class GorillaGo2Slide(Slide):
    kicker, title = "Article 1 · Gorilla", "Let the LLM call tools, but only real ones"
    kicker_color = C1
    hints = "Q: next request   ·   1 / 2 / 3 or click: check a candidate answer   ·   → next: VoxPoser"

    def enter(self):
        super().enter()
        self.qi, self.ci, self.t_c = 0, 0, 0.0

    def key(self, k):
        if k == pygame.K_q:
            self.qi, self.ci, self.t_c = (self.qi + 1) % len(REQUESTS), 0, self.t
        elif pygame.K_1 <= k <= pygame.K_3:
            self.ci, self.t_c = k - pygame.K_1, self.t
        else:
            return False
        return True

    def click(self, pos, button):
        for i in range(3):
            if inside(pos, (520, 220 + i * 52, 700, 44)):
                self.ci, self.t_c = i, self.t
                return True
        return False

    def draw(self, s):
        # ---------------- left: the paper in four points
        rrect(s, CARD, (60, 140, 430, 516), 18)
        text(s, "THE PAPER (Patil et al., 2023)", (84, 156), 12, C1, True)
        pts = [("Problem", "LLMs invent API calls that don't exist (hallucination)."),
               ("Fix", "Fine-tune LLaMA-7B on 16,450 request → API-call pairs built from 1,645 real API docs."),
               ("Retriever", "Paste the current doc into the prompt, so answers follow API changes."),
               ("Check", "Parse the answer into a syntax tree (AST) and match it against the API database.")]
        y = 182
        for h1, body in pts:
            text(s, h1, (84, y), 15, TEXT, True)
            y = para(s, body, 84, y + 20, 382, 14, MUTED) + 10
        text(s, "ACCURACY WITH NO DOCS (TorchHub / HuggingFace / TF Hub)", (84, y + 6), 11, FAINT, True)
        for j, (who, vals, col) in enumerate([("Gorilla", (59, 72, 84), C1), ("GPT-4", (39, 20, 18), PINK)]):
            yy = y + 30 + j * 40
            text(s, who, (84, yy + 2), 14, col, True)
            for h, v in enumerate(vals):
                g = ease((self.t - 0.3 - 0.1 * h) / 0.8)
                draw.rect(s, col, (160 + h * 106, yy + 4, max(1, 70 * v / 100 * g), 14), border_radius=4)
                text(s, f"{v}%", (160 + h * 106 + 70 * v / 100 * g + 4, yy + 2), 12, TEXT)
        para(s, "With the perfect doc in the prompt Gorilla reaches 67 / 91 / 94%; with a weak retriever "
                "(BM25) it can drop, because the wrong doc misleads it.", 84, y + 116, 382, 13, MUTED)
        # ---------------- right: the Go2 version
        req, wanted, cands = REQUESTS[self.qi]
        text(s, "MY GO2: AN LLM COMMANDER, CHECKED LIKE GORILLA", (520, 146), 12, C1, True)
        rrect(s, (45, 70, 110), (520, 166, 700, 42), 12)
        text(s, f"Operator: \"{req}\"", (538, 176), 17, TEXT, True)
        verdict, steps = check(cands[self.ci], wanted)
        for i, code in enumerate(cands):
            y = 220 + i * 52
            on = i == self.ci
            rrect(s, CODE_BG if on else CARD, (520, y, 700, 44), 10)
            if on:
                draw.rect(s, VERDICT[verdict], (520, y, 700, 44), 2, border_radius=10)
            text(s, f"{i + 1}", (538, y + 12), 15, FAINT, True)
            text(s, code, (566, y + 11), 17, CODE_TXT, mono=True)
            if on:
                text(s, verdict.upper(), (1204, y + 13), 14, VERDICT[verdict], True, anchor="topright")
        # the check, step by step
        rrect(s, CARD, (520, 384, 700, 172), 14)
        el = self.t - self.t_c
        for j, (step, ok, note) in enumerate(steps):
            if el < 0.25 * j:
                break
            y = 400 + j * 38
            mark(s, ok, (544, y + 10), 14, GREEN if ok else CORAL)
            text(s, step, (564, y), 15, TEXT, True)
            text(s, note, (840, y + 1), 14, MUTED if ok else CORAL)
        # what this means for the dog
        rrect(s, CARD2, (520, 568, 700, 88), 14)
        para(s, "Today my mission code (go2_stream) maps a detected class to a fixed action: chair → Sit, "
                "person → Hello, bottle → Content, under speed caps. An LLM layer could take free-form requests, "
                "but only if every call it writes passes a check like this before it reaches the dog.",
             538, 578, 666, 14, TEXT)
