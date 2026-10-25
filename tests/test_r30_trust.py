import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import r30_trust as r30  # noqa: E402


def test_step0_weight_is_uniform_0982_and_in_range():
    with torch.no_grad():
        w = r30.TrustNet()(torch.randn(2, 5, 64, 96))
    expected = r30.FLOOR_W + (1 - r30.FLOOR_W) * torch.sigmoid(torch.tensor(r30.BIAS))
    assert torch.allclose(w, expected.expand_as(w)) and abs(float(expected) - 0.982) < 1e-3
    assert bool(((w > 0) & (w <= 1)).all())
    assert w.shape == (2, 1, 64, 96)  # one trust value per pixel (the L4 smoke found 3)


def test_engagement_splits_edges_from_rest():
    proxy = np.zeros((10, 10))
    proxy[:, 9] = 5.0  # the strong-edge band (top 10 %)
    w = np.ones((10, 10))
    w[:, 9] = 0.1
    e = r30.engagement(w, proxy, np.ones((10, 10), bool))
    assert e["lt_0.5_edges"] == 1.0 and e["lt_0.5_rest"] == 0.0 and abs(e["lt_0.5"] - 0.1) < 1e-9
