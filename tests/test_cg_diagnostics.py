"""Independent interpolation, direct solutions and ill-conditioned SPD controls."""

import numpy as np
import pytest
import torch

from gyrorestore.cg_diagnostics import compare_dense, dense_reference
from gyrorestore.operator import MotionBlur


def test_independent_dense_blur_with_boundaries_and_multiple_poses():
    poses = np.repeat(np.eye(3)[None], 3, 0)
    poses[:, 0, 2] = [-0.7, 0.2, 0.8]
    poses[:, 1, 2] = [0.2, -0.3, 0.5]
    weights = np.array([0.25, 0.5, 0.25])
    mask = np.ones((5, 6), dtype=bool)
    mask[2, 3] = False
    op = MotionBlur(
        torch.from_numpy(poses), torch.from_numpy(weights), (5, 6), mask=torch.from_numpy(mask)
    )
    image = torch.randn(1, 5, 6, dtype=torch.float64)
    independent = dense_reference(poses, weights, (5, 6), mask)
    np.testing.assert_allclose(
        independent @ image.numpy().ravel(), op.forward(image).numpy().ravel(), atol=1e-12
    )


def test_diagonal_preconditioner_and_direct_reference():
    matrix = np.diag(np.logspace(0, 5, 16))
    result = compare_dense(matrix, np.ones(16), np.zeros(16), budgets=(2, 100))
    assert result["condition_number"] == pytest.approx(1e5)
    short = [r for r in result["rows"] if r["budget"] == 2]
    assert not short[0]["converged"] and not short[1]["converged"]
    assert short[2]["converged"] and short[2]["iterations"] == 1
    assert short[2]["relative_solution_error"] < 1e-12
    assert all(r["converged"] for r in result["rows"] if r["budget"] == 100)


@pytest.mark.parametrize(
    "matrix", [-np.eye(2), np.array([[1.0, 1.0], [0.0, 1.0]]), np.full((2, 2), np.nan)]
)
def test_invalid_reference_problem(matrix):
    with pytest.raises(ValueError, match="positive-definite"):
        compare_dense(matrix, np.ones(2), np.zeros(2))
