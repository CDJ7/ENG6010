"""Q1 lab session, guided (real/LAB_CHECKLIST.md): teleop recordings (Part A), DreamerV3 runs (Part B), and
keyboard driving to put the dog back on the start mark. Everything goes over the lab router (WebRTC, --link wifi).

    ~/go2venv/bin/python real/q1_session.py

Menu:  a = Part A recording to a goal (YOU drive with the laptop keys, ESC ends it)
       w = Part A wander recording (no goal, 30-60 s around the obstacles)
       b = Part B run to a goal (THE DOG WALKS ON ITS OWN; any key in this terminal stops it)
       d = drive with the keys (reposition; nothing recorded)
       g = change a goal's measured numbers      q = quit
Goals are measured from the start cross S: metres forward and metres LEFT of the dog's start heading.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q1 = HERE.parent
FINAL = Q1.parent
RAW = Q1 / "training_data" / "real_teleop" / "raw"
DEPLOY = Q1 / "results" / "deploy"
SHEET = HERE / "lab_sheet_s1.csv"
CKPT = "results/runs/main_s0/final.pt"
COLS = ["date", "run", "goal", "fwd_m", "left_m", "obstacles", "result_printed", "tape_dist_to_goal_m",
        "contact(y/n)", "takeover(y/n)", "video_file", "notes"]
# The goal mark used in the lab (6 Dec): 3.0 m straight ahead of S for every goal; the goals differ by obstacles.
GOALS = {"G1": [3.0, 0.0, "none (straight line)"],
         "G2": [3.0, 0.0, "one box on the straight line at 1.5 m forward"],
         "G3": [3.0, 0.0, "two boxes forming a gap ~1.0 m wide"],
         "G4": [3.0, 0.0, "a chair + a bin, path must go round them"]}
SESSION = "s1"
IP = "192.168.0.10"
PY = sys.executable


def ask(prompt, default=""):
    v = input(f"  {prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return v or default


def yn(prompt, default="n"):
    return "y" if ask(prompt + " y/n", default).lower().startswith("y") else "n"


def next_episode():
    nums = [int(p.name.rsplit("_ep", 1)[1]) for p in RAW.glob(f"{SESSION}_ep*") if (p / "meta.json").exists()] \
        if RAW.exists() else []
    return max(nums) + 1 if nums else 0


def counts():
    a = {}
    for m in RAW.glob(f"{SESSION}_ep*/meta.json") if RAW.exists() else []:
        g = json.loads(m.read_text()).get("notes", "").split(",")[0]
        a[g] = a.get(g, 0) + 1
    b = {}
    if SHEET.exists():
        for r in csv.DictReader(open(SHEET)):
            b[r["goal"]] = b.get(r["goal"], 0) + 1
    return a, b


def pick_goal():
    g = ask("Goal (G1-G4)", "G1").upper()
    if g not in GOALS:
        print("  unknown goal")
        return None
    f, l, obs = GOALS[g]
    print(f"  {g}: {f} m forward, {l} m left; obstacles: {obs}")
    return g


def main():
    print(__doc__.split("\n\n")[0], "\n")
    if subprocess.run(["ping", "-c", "1", "-W", "2", IP], stdout=subprocess.DEVNULL).returncode != 0:
        print(f"WARNING: the dog at {IP} does not answer ping.\n")
    while True:
        a, b = counts()
        print("=" * 72)
        for g, (f, l, obs) in GOALS.items():
            print(f"  {g}: fwd {f:+.2f} m, left {l:+.2f} m | Part A recordings {a.get(g, 0)} | Part B runs {b.get(g, 0)}")
        print(f"  wander recordings: {a.get('wander', 0)}")
        c = input("a = record to goal   w = wander   b = DreamerV3 run   d = drive   g = edit goal   q = quit > ").strip().lower()
        if c == "q":
            break
        if c == "d":
            print("  Connecting... drive with W/S/A/D/Q/E, ESC when done.\n")
            subprocess.run([PY, str(FINAL / "drive_keyboard.py"), "--ip", IP], cwd=FINAL)
        elif c == "g":
            g = pick_goal()
            if g:
                GOALS[g][0] = float(ask("Forward (m)", str(GOALS[g][0])))
                GOALS[g][1] = float(ask("Left (m, negative = right)", str(GOALS[g][1])))
                GOALS[g][2] = ask("Obstacles", GOALS[g][2])
        elif c in ("a", "w"):
            g = pick_goal() if c == "a" else "wander"
            if not g:
                continue
            ep = next_episode()
            cmd = [PY, "real/record_teleop.py", "--link", "wifi", "--ip", IP, "--drive", "keyboard",
                   "--session", SESSION, "--episode", str(ep)]
            if c == "a":
                f, l, obs = GOALS[g]
                cmd += ["--goal", str(f), str(l), "--notes", f"{g}, obstacles: {obs}"]
                print("  Dog on S facing the arrow. Drive smoothly to the goal mark, ESC when it stands on it.")
            else:
                cmd += ["--notes", "wander, no goal"]
                print("  Drive around the obstacles for 30-60 s, ESC to end.")
            input("  Enter to connect and start recording > ")
            subprocess.run(cmd, cwd=Q1)
            ct = ask("If the dog touched anything: seconds into the recording (Enter = none)")
            m = RAW / f"{SESSION}_ep{ep:02d}" / "meta.json"
            if ct and m.exists():
                meta = json.loads(m.read_text())
                meta["collision_t"] = float(ct)
                m.write_text(json.dumps(meta, indent=1))
        elif c == "b":
            g = pick_goal()
            if not g:
                continue
            f, l, obs = GOALS[g]
            n = 1 + sum(1 for p in DEPLOY.glob(f"{g}_try*")) if DEPLOY.exists() else 1
            run = f"{g}_try{n}"
            print(f"  {run}. Dog on S facing the arrow. Nobody within 1 m of the path, 2 m clear beyond the goal,")
            print("  remote in hand, phone filming. ANY KEY in this terminal stops the dog.")
            if input("  Enter = GO (the dog walks on its own), anything else = cancel > ").strip():
                continue
            subprocess.run([PY, "real/deploy.py", "--link", "wifi", "--ip", IP, "--ckpt", CKPT,
                            "--goal", str(f), str(l), "--run", run], cwd=Q1)
            summ = DEPLOY / run / "summary.json"
            if not summ.exists():
                print("\n  The run did not start (no summary.json): nothing to measure, no sheet row. See the error above.")
                continue
            res = json.loads(summ.read_text())["result"]
            cam = DEPLOY / run / "front.mp4"
            print(f"\n  Result printed: {res}" + (f"\n  Dog camera saved: results/deploy/{run}/front.mp4" if cam.exists() else
                                                   "\n  (no dog camera video for this run)"))
            print("  Measure with the tape (Enter = blank):")
            row = {"date": time.strftime("%Y-%m-%d"), "run": run, "goal": g, "fwd_m": f, "left_m": l,
                   "obstacles": obs, "result_printed": res,
                   "tape_dist_to_goal_m": ask("Distance dog centre -> goal mark (m); success = within 0.35"),
                   "contact(y/n)": yn("Any contact (even light)?"),
                   "takeover(y/n)": yn("Did you stop it / take over?"),
                   "video_file": ask("Video file name(s)", (f"front.mp4 (dog) + {run}.mp4 (phone)" if cam.exists() else run + ".mp4")), "notes": ask("Notes")}
            new = not SHEET.exists() or SHEET.stat().st_size == 0
            with open(SHEET, "a", newline="") as fh:
                w = csv.DictWriter(fh, COLS)
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"  -> row added to {SHEET.name}")


if __name__ == "__main__":
    main()
