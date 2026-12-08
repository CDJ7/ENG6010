"""
interactive_presentation.py - the ENG 6010 Final Exam as a live Python slideshow (about 5 minutes, 8 slides).

    cd Final_Exam
    ~/venv_vla/bin/python presentation/interactive_presentation.py              # windowed
    ~/venv_vla/bin/python presentation/interactive_presentation.py --fullscreen
    ~/venv_vla/bin/python presentation/interactive_presentation.py --screenshots presentation/screenshots

Keys: Right / Space next · Left back · F fullscreen · Esc quit. Slides 3 and 4: keys 1-4 (or click the chips).
Needs pygame, numpy and opencv-python. Built on the Reading 7 engine (engine.py, copied).

    1 Title and the process       5 Q2 task, model, data
    2 Q1 data collection + model   6 Q2 simulation + offline results
    3 Q1 the three questions       7 Q2 real dog: fixes, detector, results + video
    4 Q1 results + videos          8 Conclusions
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from engine import run_cli  # noqa: E402
from slides_final import SLIDES  # noqa: E402


def main():
    run_cli(SLIDES, "ENG 6010 · Final Exam · Teaching a Go2 to Navigate", __doc__)


if __name__ == "__main__":
    main()
