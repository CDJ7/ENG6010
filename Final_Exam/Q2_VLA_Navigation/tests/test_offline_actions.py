import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from offline_actions import metrics  # noqa: E402


def test_metrics_mae_and_turn_agreement():
    true = np.array([[0.2, 0.0, 0.3], [0.1, 0.0, -0.3], [0.3, 0.0, 0.0]])
    pred = np.array([[0.1, 0.0, 0.2], [0.1, 0.0, 0.3], [0.3, 0.0, 0.0]])
    m = metrics(pred, true)
    assert abs(m["mae_vx"] - 0.1 / 3) < 1e-4
    assert abs(m["mae_wz"] - 0.7 / 3) < 1e-4
    assert m["turn_frames"] == 2
    assert m["turn_direction_agree"] == 0.5


def test_metrics_no_turns():
    z = np.zeros((4, 3))
    assert metrics(z, z)["turn_direction_agree"] is None
