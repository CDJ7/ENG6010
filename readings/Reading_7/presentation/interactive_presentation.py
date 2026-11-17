"""
interactive_presentation.py - Reading 7 as a live, interactive Python slideshow.

    cd readings/Reading_7
    python presentation/interactive_presentation.py              # windowed
    python presentation/interactive_presentation.py --fullscreen

Keys: Right / Space / PageDown next · Left / PageUp back · F fullscreen · Esc quit.
Each slide lists its own interactive keys in the bar at the bottom.

Eight slides (a 5-minute talk), each tied to my Go2 crime-scene dog project:
    Article 1  Gorilla              an AST-style checker for LLM-written Go2 SportClient calls
    Article 2  VoxPoser             3D value surface + planner lab (greedy vs A*, weights, the trap)
    Article 3  Language to Rewards  my Q3 search reward written L2R-style, edited by language
    Article 4  Kine2Go              data factory + the imitation reward kernels
Numbers about my demos come from results/summary.json (python evaluate.py);
numbers from the papers are labelled as such on the slides.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from engine import run_cli  # noqa: E402
from slides_closing import Go2StackSlide  # noqa: E402
from slides_gorilla import GorillaGo2Slide  # noqa: E402
from slides_kine2go import KineIdeaSlide, KineRewardSlide  # noqa: E402
from slides_l2r import L2RGo2Slide  # noqa: E402
from slides_overview import TitleSlide  # noqa: E402
from slides_voxposer import VoxIdeaSlide, VoxLabSlide  # noqa: E402

# 8 slides for a talk of 5 minutes or less (about 35 s each)
SLIDES = [TitleSlide,
          GorillaGo2Slide,
          VoxIdeaSlide, VoxLabSlide,
          L2RGo2Slide,
          KineIdeaSlide, KineRewardSlide,
          Go2StackSlide]


def main():
    path = os.path.join(ROOT, "results", "summary.json")
    if not os.path.exists(path):
        sys.exit("results/summary.json not found - run `python evaluate.py` first.")
    with open(path) as f:
        summary = json.load(f)
    run_cli(SLIDES, "ENG 6010 · Reading 7 · From Words to Motors", __doc__, context={"summary": summary})


if __name__ == "__main__":
    main()
