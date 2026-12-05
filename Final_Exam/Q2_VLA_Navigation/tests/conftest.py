import sys
from pathlib import Path

Q2 = Path(__file__).resolve().parents[1]
for p in (str(Q2.parent), str(Q2), str(Q2 / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
