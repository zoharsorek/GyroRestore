"""019 §13: the input-derived saturation mask."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_unrolled import shift_operator  # noqa: E402

from gyrorestore.saturation import light  # noqa: E402


def test_base_dilation_and_spread():
    op = shift_operator((20, 20))
    y = torch.zeros(20, 20, 3)
    y[10, 10, 1] = 0.99
    base = light(y, op, 0.98, False, False)
    assert base.shape == (20, 20) and base.sum() == 1
    assert light(y, op, 0.98, True, False).sum() == 49
    spread = light(y, op, 0.98, False, True)
    assert (spread | base).sum() == spread.sum() and spread.sum() > 1  # spread contains base
    assert light(y, op, 0.995, False, False).sum() == 0
