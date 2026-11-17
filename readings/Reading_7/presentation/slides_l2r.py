"""
slides_l2r.py - Article 3 (Language to Rewards) in one slide, applied to the
Go2: my Test 2 Q3 search reward rewritten in L2R's style, with plain-language
corrections that edit one line each.
"""

import math

from engine import *  # noqa: F401,F403
from engine import Slide

C3 = VIOLET
CODE_TXT = (220, 227, 239)

# My Q3 reward weights (Test2/config/q3_env.yaml, policy v4)
BASE = dict(find=10.0, progress=2.0, stain_step=1.0, stain_entry=8.0, collision=0.5, severe=20.0,
            time=0.01, all_found=20.0)
LABELS = dict(find="find evidence", progress="progress", stain_step="on a stain", stain_entry="new stain",
              collision="bump", severe="severe bump", time="time", all_found="all found")
SIGN = dict(find=1, progress=1, stain_step=-1, stain_entry=-1, collision=-1, severe=-1, time=-1, all_found=1)
CORRECTIONS = [("Be more careful around the blood.", "stain_entry", 2.0),
               ("Don't bump into the furniture.", "collision", 4.0),
               ("Hurry up, we're short on time.", "time", 5.0),
               ("Finding evidence matters most.", "find", 1.5)]


def code_lines(w):
    return [("reset_reward()", None),
            (f"set_find_reward(per_item={w['find']:g})", "find"),
            (f"set_progress_reward(per_metre={w['progress']:g})", "progress"),
            (f"set_stain_penalty(per_step={w['stain_step']:g}, per_entry={w['stain_entry']:g})", "stain_entry"),
            (f"set_collision_penalty(per_step={w['collision']:g}, severe={w['severe']:g})", "collision"),
            (f"set_time_penalty(per_step={w['time']:g})", "time"),
            (f"set_all_found_bonus({w['all_found']:g})", "all_found")]


class L2RGo2Slide(Slide):
    kicker, title = "Article 3 · Language to Rewards", "Say what success looks like; let an optimiser find how"
    kicker_color = C3
    hints = "1-4: say a correction to the dog's reward   ·   R: reset   ·   → next: Kine2Go"

    def enter(self):
        super().enter()
        self.w = dict(BASE)
        self.last = None

    def key(self, k):
        if pygame.K_1 <= k <= pygame.K_4:
            phrase, term, f = CORRECTIONS[k - pygame.K_1]
            self.w[term] = round(self.w[term] * f, 3)
            self.last = (phrase, term, self.t)
        elif k == pygame.K_r:
            self.enter()
        else:
            return False
        return True

    def click(self, pos, button):
        for i in range(4):
            if inside(pos, (520 + (i % 2) * 352, 470 + (i // 2) * 40, 344, 32)):
                return self.key(pygame.K_1 + i)
        return False

    def draw(self, s):
        # ---------------- left: the paper
        rrect(s, CARD, (60, 140, 430, 516), 18)
        text(s, "THE PAPER (Yu et al., 2023)", (84, 156), 12, C3, True)
        stages = [("comments", "User", "\"Make the robot dog stand up on two feet.\""),
                  ("language", "Motion Descriptor (LLM)", "fills a fixed template: torso pitch, height…"),
                  ("code", "Reward Coder (LLM)", "writes reward code: R = −Σ wᵢ·rᵢ²"),
                  ("cogs", "MuJoCo MPC", "finds the motion in real time, no training")]
        f = (self.t * 0.5) % 1.0
        for i, (ic, h1, h2) in enumerate(stages):
            y = 184 + i * 74
            on = int(f * 4) == i
            icon(s, ic, (104, y + 22), 38, C3 if on else mix(CARD, C3, 0.5))
            text(s, h1, (134, y + 4), 15, TEXT, True)
            para(s, h2, 134, y + 24, 340, 13, MUTED)
            if i < 3:
                draw.line(s, GRID, (104, y + 44), (104, y + 70), 2)
        text(s, "17 TASKS (quadruped + dexterous hand)", (84, 488), 11, FAINT, True)
        for j, (lab, v, col) in enumerate([("reward + MPC", 0.90, C3), ("fixed skill library", 0.50, GRAY)]):
            cx = 160 + j * 200
            g = ease((self.t - 0.2 - 0.3 * j) / 1.0)
            ring(s, (cx, 566), 44, v * g, col, 11)
            text(s, f"{v * g:.0%}", (cx, 566), 20, TEXT, True, anchor="center")
            text(s, lab, (cx, 616), 12, col, True, anchor="midtop")
        # ---------------- right: my Q3 reward in L2R style
        text(s, "MY GO2 (Test 2, Q3): THE EVIDENCE-SEARCH REWARD, WRITTEN L2R-STYLE", (520, 146), 12, C3, True)
        rrect(s, CODE_BG, (520, 166, 420, 228), 12)
        changed = self.last[1] if self.last and self.t - self.last[2] < 4 else None
        for j, (ln, term) in enumerate(code_lines(self.w)):
            y = 178 + j * 30
            hit = term is not None and term == changed
            if hit:
                rrect(s, (24, 60, 44), (526, y - 3, 408, 24), 5)
            text(s, ln, (534, y), 12, GREEN if hit else CODE_TXT, mono=True)
        # weight bars (log-ish scale so 0.01 and 20 both show)
        rrect(s, CARD, (952, 166, 268, 228), 12)
        text(s, "TERM WEIGHTS", (968, 176), 11, FAINT, True)
        for j, key in enumerate(BASE):
            y = 198 + j * 24
            v = self.w[key]
            col = GREEN if SIGN[key] > 0 else CORAL
            if key == changed:
                col = AMBER
            text(s, LABELS[key], (968, y), 12, TEXT)
            bw = 80 * (math.log10(v) + 2.3) / 3.0
            draw.rect(s, col, (1060, y + 3, max(2, bw), 11), border_radius=3)
            text(s, f"{'+' if SIGN[key] > 0 else '−'}{v:g}", (1210, y), 12, col, True, anchor="topright")
        text(s, "illustrative API; same 8 terms and weights as Test2/config/q3_env.yaml", (520, 400), 11, FAINT)
        # corrections
        text(s, "SAY A CORRECTION", (520, 448), 12, C3, True)
        for i, (phrase, _, _) in enumerate(CORRECTIONS):
            x, y = 520 + (i % 2) * 352, 470 + (i // 2) * 40
            rrect(s, CARD2, (x, y, 344, 32), 16)
            text(s, f"{i + 1}  \"{phrase}\"", (x + 14, y + 8), 13, TEXT)
        # the key contrast
        rrect(s, CARD2, (520, 560, 700, 96), 14)
        if self.last:
            text(s, f"you: \"{self.last[0]}\" → one line of the reward changed", (538, 570), 14, C3, True)
        else:
            text(s, "THE DIFFERENCE THAT MATTERS", (538, 570), 12, C3, True)
        para(s, "L2R: change the reward, MPC re-optimises in seconds. My Q3: every reward change meant "
                "retraining PPO (6 M steps, about 53 min); e.g. raising the new-stain penalty from 3 to 8 "
                "between v2 and v4. L2R's idea would let me tune the dog's search by talking to it.",
             538, 594, 666, 14, TEXT)
