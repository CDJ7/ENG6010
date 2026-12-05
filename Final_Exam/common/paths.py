"""One place that knows where things are, and that caps CPU threads.

    from common.paths import setup, PHASE2
    setup()                       # threads cap + reference repo on sys.path

The reference repo (Unitree-Dog-Claude-Dog-) is imported, never modified. Its location comes from
`Final_Exam/config.yaml` (GO2_REPO, relative to ENG6010/) or the GO2_REPO environment variable.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

FINAL = Path(__file__).resolve().parents[1]                 # ENG6010/Final_Exam
CFG = yaml.safe_load((FINAL / "config.yaml").read_text())
_repo = os.environ.get("GO2_REPO", CFG["GO2_REPO"])
GO2_REPO = (Path(_repo) if Path(_repo).is_absolute() else (FINAL.parent / _repo)).resolve()
PHASE2 = GO2_REPO / "Phase_2_Investigator"
GO2_STREAM = GO2_REPO / "go2_stream"
THREADS = int(os.environ.get("FINAL_THREADS", CFG.get("threads", 2)))


def cap_threads(n: int = THREADS):
    """Cap numpy / OpenMP / PyTorch threads (call before heavy imports where possible)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(n))
    try:
        import torch
        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except (ImportError, RuntimeError):
        pass


def setup(phase2: bool = True):
    """Cap threads, set MUJOCO_GL, and put the reference repo's Phase 2 on sys.path."""
    cap_threads()
    os.environ.setdefault("MUJOCO_GL", CFG.get("mujoco_gl", "egl"))
    if str(FINAL) not in sys.path:
        sys.path.insert(0, str(FINAL))
    if phase2:
        if not PHASE2.exists():
            raise SystemExit(f"Reference repo not found at {GO2_REPO}. Clone it next to ENG6010 with\n"
                             "  git clone --recurse-submodules https://github.com/CDJ7/Unitree-Dog-Claude-Dog-.git\n"
                             "or set GO2_REPO / Final_Exam/config.yaml.")
        if str(PHASE2) not in sys.path:
            sys.path.append(str(PHASE2))
    return PHASE2


def import_q1_envs():
    """Q1's `envs` package under the name `q1envs` (Q2 has its own `envs` package)."""
    import importlib.util
    if "q1envs" in sys.modules:
        return sys.modules["q1envs"]
    pkg = FINAL / "Q1_DreamerV3_WorldModel" / "envs"
    spec = importlib.util.spec_from_file_location("q1envs", pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["q1envs"] = mod
    spec.loader.exec_module(mod)
    return mod
