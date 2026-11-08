"""The invariant control changes spatial dependence, not the center trajectory."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s61_ringing import frozen_path

from gyrorestore.operator import MotionBlur


def test_frozen_path_preserves_center_but_removes_spatial_variation():
    h = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    h[1] = torch.tensor([[1.0, 0.03, 0.2], [0.02, 1.0, -0.1], [0.001, 0.0, 1.0]], dtype=h.dtype)
    p = h.new_tensor([5.0, 6.0, 1.0])
    f = frozen_path(h, (5.0, 6.0))
    q = h @ p
    r = f @ p
    torch.testing.assert_close(q[:, :2] / q[:, 2:], r[:, :2] / r[:, 2:])
    other = p + h.new_tensor([3.0, 2.0, 0.0])
    q2 = f @ other
    torch.testing.assert_close(q2[:, :2] - other[:2], r[:, :2] - p[:2])
    assert not torch.allclose((h @ other)[:, :2] / (h @ other)[:, 2:] - other[:2], r[:, :2] - p[:2])


def test_translation_only_operator_is_unchanged():
    torch.manual_seed(61)
    h = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    h[:, :2, 2] = torch.randn(3, 2, dtype=h.dtype)
    f = frozen_path(h, (5.0, 6.0))
    w = torch.tensor([0.25, 0.5, 0.25], dtype=h.dtype)
    x = torch.randn(2, 17, 19, dtype=h.dtype)
    a = MotionBlur(h, w, (17, 19))
    b = MotionBlur(f, w, (17, 19), mask=a.mask)
    torch.testing.assert_close(a.forward(x), b.forward(x), atol=1e-14, rtol=1e-14)
