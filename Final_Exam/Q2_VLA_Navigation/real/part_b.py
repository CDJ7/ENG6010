"""Q2 Part B, guided: SmolVLA drives the real Go2 to a named object (THE DOG WALKS ON ITS OWN).
Claude never runs this; you do, with the remote in hand and the area clear.

    # detector-guided VLA (YOLO-World from the dog repo steers while it sees the target; the default):
    ~/venv_vla/bin/python real/part_b.py --ckpt results/train/sim_real_v2_gpu/checkpoints/last/pretrained_model --tag sim_real_v2_det
    # the VLA alone (for the comparison):
    ~/venv_vla/bin/python real/part_b.py --ckpt results/train/sim_real_v2_gpu/checkpoints/last/pretrained_model --tag sim_real_v2 --detector off
    ~/venv_vla/bin/python real/part_b.py --ckpt results/train/sim_only_gpu/checkpoints/last/pretrained_model --tag sim_only

The run plan (real/LAB_CHECKLIST.md, Part B), built from the objects in the room:
  10 runs with training phrasings, 5 with held-out phrasings (never trained on), 3 wrong-object checks (two objects
  of the same colour, asked for in turn). For each run: put the dog on the start mark, Enter, watch; ANY KEY in this
  terminal stops the dog (the remote too, if paired). Afterwards it asks for the tape measurements and appends a
  row to real/lab_sheet_s1.csv. Runs already in the sheet for this checkpoint tag are skipped on restart.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q2 = HERE.parent
sys.path.insert(0, str(Q2))
from envs.objects import TEST_TEMPLATES, TRAIN_TEMPLATES  # noqa: E402

SHEET = HERE / "lab_sheet_s1.csv"
COLS = ["date", "run", "checkpoint", "layout", "start", "instruction", "target", "phrasing(train/test)",
        "result_printed", "nose_to_target_m", "nearest_other_object", "nose_to_nearest_other_m", "success(y/n)",
        "wrong_object(y/n)", "contact(y/n)", "takeover(y/n)", "video_file", "notes"]
STARTS = ["S", "S2", "S3"]


def split_obj(name):
    w = name.strip().split()
    return (w[0], " ".join(w[1:])) if len(w) > 1 else ("", w[0])


def phrase(t, name):
    c, o = split_obj(name)
    return " ".join(t.format(c=c, o=o).split())


def plan(objects):
    runs = []
    for i in range(10):
        o = objects[i % len(objects)]
        runs.append(("train", o, phrase(TRAIN_TEMPLATES[i % len(TRAIN_TEMPLATES)], o)))
    for i in range(5):
        o = objects[(i + 1) % len(objects)]
        runs.append(("test", o, phrase(TEST_TEMPLATES[i % len(TEST_TEMPLATES)], o)))
    by_colour = {}
    for o in objects:
        by_colour.setdefault(split_obj(o)[0], []).append(o)
    pair = next((v for v in by_colour.values() if len(v) >= 2), objects[:2])
    for i in range(3):
        o = pair[i % 2]
        runs.append(("wrong-object check", o, phrase("go to the {c} {o}", o)))
    return runs


def ask(prompt, default=""):
    v = input(f"  {prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return v or default


def yn(prompt, default="n"):
    return "y" if ask(prompt + " y/n", default).lower().startswith("y") else "n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True, help="checkpoint name for the sheet and run folders, e.g. sim_real")
    ap.add_argument("--objects", nargs="*", help="default: the objects named in the L2 test demos")
    ap.add_argument("--layout", default="L2")
    ap.add_argument("--ip", default="192.168.0.10")
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--quick", action="store_true",
                    help="condensed plan (8 Dec): per object one training phrasing (runs 00/01/03) and one held-out phrasing "
                         "(runs 10/12/13) of the full plan, same run numbers; give the objects without the vacuum")
    ap.add_argument("--detector", choices=["guide", "show", "off"], default="guide",
                    help="guide: YOLO-World steers while it sees the target (VLA otherwise); show: boxes in the window only; off")
    a = ap.parse_args()
    if not (Q2 / a.ckpt).exists() and not Path(a.ckpt).exists():
        raise SystemExit(f"checkpoint not found: {a.ckpt}")
    if subprocess.run(["pgrep", "-f", "lerobot.*train|train_smolvla"], stdout=subprocess.DEVNULL).returncode == 0:
        print("WARNING: a SmolVLA training run is using the GPU; the model will be slow. Better wait for it to finish.")
    elif subprocess.run(["pgrep", "-f", "scripts/evaluate.py|real/deploy.py --link sim"], stdout=subprocess.DEVNULL).returncode == 0:
        print("NOTE: the simulator evaluation is sharing the GPU; the dog's model may react a little slower (it stands\n"
              "still while it thinks, so this is safe). The run's latency is in its summary.json.")
    objects = a.objects
    if not objects:
        metas = sorted((Q2 / "training_data/raw_real/real_test").glob("*/meta.json"))
        objects = json.loads(metas[-1].read_text())["objects_named"] if metas else []
    if not objects:
        raise SystemExit("give --objects")
    runs = plan(objects)
    if a.quick:
        full = plan(["red box", "black backpack", "black vacuum", "blue bin"])   # run numbers of the full L2 plan
        runs = {i: full[i] for i in (0, 1, 3, 10, 12, 13)}
    else:
        runs = dict(enumerate(runs))
    done = set()
    if SHEET.exists():
        done = {r["run"] for r in csv.DictReader(open(SHEET)) if r.get("checkpoint") == a.tag}
    print(__doc__.split("\n\n")[0])
    print(f"\nCheckpoint {a.tag}: {a.ckpt}\nObjects ({a.layout}): {objects}\n{len(runs)} runs, {len(done)} already in the sheet.\n")
    for i, (kind, target, instr) in runs.items():
        run = f"{a.layout}_{a.tag}_{i:02d}"
        if run in done:
            continue
        start = STARTS[i % len(STARTS)]
        print("=" * 72)
        print(f"Run {i + 1}/{len(runs)}  {run}   ({kind} phrasing)")
        print(f"  start mark : {start}\n  target     : {target}\n  instruction: \"{instr}\"")
        print("  Face the dog so the target is in view (unless the instruction says \"turn around\"). Clear the area\n"
              "  (nobody within 1 m of the path), remote in hand. The dog's camera is saved to front.mp4.")
        c = input("Enter = GO (dog walks)   e = edit   s = skip   q = quit > ").strip().lower()
        if c == "q":
            break
        if c == "s":
            continue
        if c == "e":
            target, instr, start = ask("Target", target), ask("Instruction", instr), ask("Start mark", start)
        cmd = [sys.executable, str(HERE / "deploy.py"), "--link", "wifi", "--ip", a.ip, "--ckpt", a.ckpt,
               "--instruction", instr, "--device", "cuda", "--no-stop-think", "--max-seconds", str(a.max_seconds),
               "--run", run, "--detector", a.detector, "--target", target, "--objects", *objects]
        print("\nStarting. A window opens with the dog's camera, what it detects, the VLA's plan and every command sent.\n"
              "SPACE/ESC in that window stops the dog (W/S/A/D/Q/E there = you take over). With this terminal focused,\n"
              "ANY KEY stops it. The remote always works. The dog's built-in obstacle avoidance is off during the run\n"
              "(our safety layer stops it 0.40 m from obstacles) and is switched back on at the end.\n")
        subprocess.run(cmd, cwd=Q2)
        summ = Q2 / "results/deploy" / run / "summary.json"
        result = json.loads(summ.read_text())["result"] if summ.exists() else "no summary (crashed?)"
        print(f"\nResult printed: {result}\nNow measure with the tape (Enter = blank):")
        row = {"date": time.strftime("%Y-%m-%d"), "run": run, "checkpoint": a.tag, "layout": a.layout, "start": start,
               "instruction": instr, "target": target, "phrasing(train/test)": "test" if kind == "test" else "train",
               "result_printed": result,
               "nose_to_target_m": ask("Nose to target (m)"),
               "nearest_other_object": ask("Nearest other object"),
               "nose_to_nearest_other_m": ask("Nose to that object (m)"),
               "success(y/n)": yn("Success (stopped within 0.75 m of the target, closest to it)?"),
               "wrong_object(y/n)": yn("Went to a wrong object?"),
               "contact(y/n)": yn("Any contact?"),
               "takeover(y/n)": yn("Did you take over / stop it?"),
               "video_file": ask("Video file name", run + ".mp4"),
               "notes": ask("Notes")}
        new = not SHEET.exists() or SHEET.stat().st_size == 0
        with open(SHEET, "a", newline="") as f:
            w = csv.DictWriter(f, COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"  -> row added to {SHEET.name}\n")
    print("Done. Results: results/deploy/<run>/ (log.jsonl, summary.json, front.mp4 = the dog's camera) and real/lab_sheet_s1.csv.")


if __name__ == "__main__":
    main()
