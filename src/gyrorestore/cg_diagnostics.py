"""Independent dense references for development-only convergence diagnosis."""

import time

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import cg

from gyrorestore.solver import conjugate_gradient


def dense_reference(poses, weights, shape, mask):
    """Build a small blur matrix using SciPy interpolation, independent of our stencil."""
    height, width = shape
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x))).reshape(3, -1)
    basis = np.eye(height * width).reshape(-1, height, width)
    matrix = np.zeros((height * width, height * width))
    for pose, weight in zip(poses, weights, strict=True):
        q = pose @ pixels
        coordinates = np.stack((q[1] / q[2], q[0] / q[2]))
        for column, image in enumerate(basis):
            matrix[:, column] += weight * map_coordinates(
                image, coordinates, order=1, mode="grid-constant", prefilter=False
            )
    return matrix * np.asarray(mask).reshape(-1, 1)


def compare_dense(matrix, rhs, initial, *, budgets=(100, 300, 1000), rtol=1e-5):
    """Compare direct solve, our CG, SciPy CG and exact-diagonal Jacobi CG."""
    matrix, rhs, initial = [np.asarray(x, dtype=np.float64) for x in (matrix, rhs, initial)]
    if (
        matrix.shape != (rhs.size, rhs.size)
        or rhs.ndim != 1
        or initial.shape != rhs.shape
        or not np.isfinite(matrix).all()
        or not np.isfinite(rhs).all()
        or not np.isfinite(initial).all()
        or not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0)
        or np.linalg.eigvalsh(matrix).min() <= 0
    ):
        raise ValueError("require a finite symmetric positive-definite dense problem")
    eigenvalues = np.linalg.eigvalsh(matrix)
    direct = np.linalg.solve(matrix, rhs)
    normalizer = max(np.linalg.norm(rhs), 1e-30)
    rows = []
    for budget in budgets:
        for method in ("ours", "scipy", "scipy_jacobi"):
            started = time.perf_counter()
            if method == "ours":
                tensor = torch.from_numpy(matrix)
                result = conjugate_gradient(
                    lambda x, tensor=tensor: tensor @ x,
                    torch.from_numpy(rhs),
                    initial=torch.from_numpy(initial),
                    steps=budget,
                    rtol=rtol,
                )
                estimate, iterations = result.image.numpy(), result.iterations
            else:
                calls = []
                estimate, _ = cg(
                    matrix,
                    rhs,
                    x0=initial,
                    rtol=rtol,
                    atol=1e-10,
                    maxiter=budget,
                    M=None if method == "scipy" else np.diag(1 / np.diag(matrix)),
                    callback=lambda x, calls=calls: calls.append(1),
                )
                iterations = len(calls)
            residual = float(np.linalg.norm(rhs - matrix @ estimate))
            rows.append(
                {
                    "method": method,
                    "budget": budget,
                    "iterations": iterations,
                    "true_relative_residual": residual / normalizer,
                    "converged": bool(residual <= max(1e-10, rtol * normalizer)),
                    "relative_solution_error": float(
                        np.linalg.norm(estimate - direct) / max(np.linalg.norm(direct), 1e-30)
                    ),
                    "wall_seconds": time.perf_counter() - started,
                }
            )
    return {"condition_number": float(eigenvalues[-1] / eigenvalues[0]), "rows": rows}
