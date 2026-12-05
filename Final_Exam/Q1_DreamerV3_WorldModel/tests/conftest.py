import sys
from pathlib import Path

Q1 = Path(__file__).resolve().parents[1]
for p in (str(Q1.parent), str(Q1)):
    if p not in sys.path:
        sys.path.insert(0, p)
