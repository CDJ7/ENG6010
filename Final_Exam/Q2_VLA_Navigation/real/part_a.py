"""Q2 Part A, guided: record language-instructed demonstrations on the real Go2, one after another.
You drive: with the laptop keys (--drive keyboard, the default: W/S/A/D/Q/E, SPACE stop, ESC ends a recording,
0.40 m/s with the 10 cm LiDAR guard) or with the Unitree remote (--drive remote: sensors only, any key
ends a recording). Nothing here drives the dog on its own.

    ~/go2venv/bin/python real/part_a.py                      # asks for the session, split and objects
    ~/go2venv/bin/python real/part_a.py --session s1 --split real_train --objects "red box" "blue box" "red chair" "orange cone"

For every demo it proposes a target (round-robin over the objects), an instruction (round-robin over the training
phrasings of envs/objects.py, every 6th one a "turn around" phrasing) and a start mark (S, S2, S3), then runs
real/record_demos.py --link wifi for it. You: put the dog on the start mark, read the instruction aloud, press
Enter, drive to the object (stop ~0.4 m in front of it, facing it, wait 1 s), press any key, answer y/n.
Episode numbers continue from what is already recorded, so the script can be stopped (q) and restarted.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q2 = HERE.parent
sys.path.insert(0, str(Q2))
from envs.objects import TRAIN_TEMPLATES, TURN_TEMPLATES  # noqa: E402

RAW = Q2 / "training_data" / "raw_real"
STARTS = ["S", "S2", "S3"]


def split_obj(name):
    """'red box' -> ('red', 'box'); 'grey trash can' -> ('grey', 'trash can')."""
    w = name.strip().split()
    return (w[0], " ".join(w[1:])) if len(w) > 1 else ("", w[0])


def phrase(template, name):
    c, o = split_obj(name)
    return " ".join(template.format(c=c, o=o).split())


def next_episode(split, session):
    d = RAW / split
    nums = [int(p.name.rsplit("_", 1)[1]) for p in d.glob(f"ep_{session}_*") if (p / "meta.json").exists()] if d.exists() else []
    return max(nums) + 1 if nums else 0


def ask(prompt, default=""):
    v = input(f"{prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return v or default


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session")
    ap.add_argument("--split", choices=["real_train", "real_test"])
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--layout")
    ap.add_argument("--ip", default="192.168.0.10")
    ap.add_argument("--drive", choices=["keyboard", "remote"])
    a = ap.parse_args()

    print(__doc__.split("\n\n")[0], "\n")
    if subprocess.run(["ping", "-c", "1", "-W", "2", a.ip], stdout=subprocess.DEVNULL).returncode != 0:
        print(f"WARNING: the dog at {a.ip} does not answer ping. Is it on and on the router?")
    session = a.session or ask("Session id", "s1")
    split = a.split or ask("Split (real_train / real_test)", "real_train")
    objects = a.objects or [o.strip() for o in ask(
        "Objects in the room, comma separated (colour first, e.g. red box, blue box, red chair, orange cone)").split(",")
        if o.strip()]
    if not objects:
        raise SystemExit("No objects given.")
    layout = a.layout or ask("Layout name", "L1" if split == "real_train" else "L2")
    drive = a.drive or ("remote" if ask("Drive with the laptop keyboard (k) or the Unitree remote (r)?", "k")
                        .lower().startswith("r") else "keyboard")
    stop_how = "press ESC" if drive == "keyboard" else "press any key"
    print(f"\nObjects: {objects}\nLayout {layout}, split {split}, session {session}.\n")

    k = 0
    while True:
        ep = next_episode(split, session)
        target = objects[k % len(objects)]
        start = STARTS[(k // len(objects)) % len(STARTS)]
        tmpl = TURN_TEMPLATES[(k // 6) % len(TURN_TEMPLATES)] if k % 6 == 5 else TRAIN_TEMPLATES[k % len(TRAIN_TEMPLATES)]
        instr = phrase(tmpl, target)
        print("=" * 72)
        print(f"Demo {ep}  ({split}, layout {layout})")
        print(f"  start mark : {start}" + ("   (target BEHIND the dog: face away from it)" if "turn around" in instr else ""))
        print(f"  target     : {target}")
        print(f"  instruction: \"{instr}\"")
        c = input("Enter = record   e = edit   n = next suggestion   l = new layout   q = quit > ").strip().lower()
        if c == "q":
            break
        if c == "n":
            k += 1
            continue
        if c == "l":
            layout = ask("Layout name", layout)
            continue
        if c == "e":
            target = ask("Target", target)
            instr = ask("Instruction", instr)
            start = ask("Start mark", start)
        notes = f"layout {layout}, start {start}"
        cmd = [sys.executable, str(HERE / "record_demos.py"), "--link", "wifi", "--ip", a.ip,
               "--session", session, "--episode", str(ep), "--split", split, "--instruction", instr,
               "--target", target, "--objects", *objects, "--notes", notes, "--drive", drive]
        print(f"Connecting... recording starts when it says 'Recording'. Drive, then {stop_how} to stop.\n")
        r = subprocess.run(cmd, cwd=Q2)
        with open(Q2 / f"logs_{session}.txt", "a") as f:
            f.write(f"part_a {split} ep {ep} target '{target}' instr '{instr}' {notes} exit {r.returncode}\n")
        if r.returncode != 0:
            print(f"\nrecord_demos exited with {r.returncode}; nothing is lost. Check the dog / network and retry.")
        k += 1
        done = len(list((RAW / split).glob(f"ep_{session}_*/meta.json"))) if (RAW / split).exists() else 0
        print(f"\n{done} demos recorded in {split} for session {session}.\n")


if __name__ == "__main__":
    main()
