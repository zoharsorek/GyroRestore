"""Independent explicit matrix rows respect RGB sampling and zero extension."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s66_verify import explicit_rows


def test_explicit_matmul_rgb_integer_shifts():
    image = torch.arange(3 * 4 * 5, dtype=torch.double).reshape(3, 4, 5)
    poses = torch.eye(3, dtype=torch.double).repeat(2, 1, 1)
    poses[:, 0, 2] = torch.tensor([1.0, -1.0])
    weights = torch.tensor([0.25, 0.75], dtype=torch.double)
    value = explicit_rows(image, poses, weights, [(2, 2), (2, 0)])
    expected = torch.stack([0.25 * image[:, 2, 3] + 0.75 * image[:, 2, 1], 0.25 * image[:, 2, 1]])
    torch.testing.assert_close(value, expected, atol=0, rtol=0)


def test_explicit_matmul_fractional_shift_affine_rgb():
    y, x = torch.meshgrid(
        torch.arange(4, dtype=torch.double), torch.arange(5, dtype=torch.double), indexing="ij"
    )
    image = torch.stack([x, y, 2 * x + 3 * y])
    pose = torch.eye(3, dtype=torch.double)[None]
    pose[0, 0, 2] = 0.25
    pose[0, 1, 2] = 0.5
    value = explicit_rows(image, pose, torch.ones(1, dtype=torch.double), [(1, 2)])
    torch.testing.assert_close(
        value, torch.tensor([[2.25, 1.5, 9.0]], dtype=torch.double), atol=0, rtol=0
    )
