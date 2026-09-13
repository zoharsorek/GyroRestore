import math

import pytest
import torch

from gyrorestore.geometry import exposure_homographies
from gyrorestore.operator import MotionBlur
from gyrorestore.uncertainty import LowRankNoise, parameter_modes


def test_low_rank_matches_dense_inverse_determinant_and_nll():
    variance = torch.rand(2, 3, dtype=torch.float64) + 0.1
    modes = torch.randn(2, 2, 3, dtype=torch.float64)
    mask = torch.tensor([[True, False, True], [True, True, False]])
    noise = LowRankNoise(variance, modes, mask=mask)
    u = modes[:, mask].T
    dense = torch.diag(variance[mask]) + u @ u.T
    residual = torch.randn_like(variance)
    expected = torch.linalg.solve(dense, residual[mask])
    torch.testing.assert_close(noise.apply(residual)[mask], expected, atol=1e-12, rtol=1e-12)
    assert noise.apply(residual)[~mask].count_nonzero() == 0
    torch.testing.assert_close(noise.logdet(), torch.linalg.slogdet(dense)[1])
    expected_nll = 0.5 * (
        (residual[mask] * expected).sum()
        + torch.linalg.slogdet(dense)[1]
        + 4 * math.log(2 * math.pi)
    )
    torch.testing.assert_close(noise.nll(residual), expected_nll)
    torch.testing.assert_close(
        noise.diagonal().apply(residual)[mask], residual[mask] / dense.diag()
    )


def test_zero_modes_and_covariance_gradients():
    variance = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, requires_grad=True)
    residual = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(LowRankNoise(variance).apply(residual), residual / variance)
    modes = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda d, u, r: LowRankNoise(d, u).nll(r), (variance, modes, residual)
    )


def test_parameter_modes_match_known_linear_covariance():
    matrix = torch.randn(6, 3, dtype=torch.float64)
    mean = torch.zeros(3, dtype=torch.float64)
    cov = torch.tensor([[2.0, 0.5, 0], [0.5, 1, 0], [0, 0, 0]], dtype=torch.float64)
    modes = parameter_modes(lambda p: (matrix @ p).reshape(2, 3), mean, cov)
    torch.testing.assert_close(modes.flatten(1).T @ modes.flatten(1), matrix @ cov @ matrix.T)
    assert not modes.requires_grad


def test_physical_modes_predict_small_perturbations():
    t = torch.linspace(0, 0.1, 8, dtype=torch.float64)
    gyro = torch.stack((t * 2, t * 0.3, t * 3), dim=1)
    k = torch.tensor([[30.0, 0, 2], [0, 30.0, 2], [0, 0, 1]], dtype=torch.float64)
    image = torch.randn(1, 5, 5, dtype=torch.float64)
    mask = torch.zeros(5, 5, dtype=torch.bool)
    mask[1:-1, 1:-1] = True

    def render(phi):
        h, w = exposure_homographies(t, gyro, k, 0.021, 0.079, samples=4, nuisance=phi)
        return MotionBlur(h, w, (5, 5), mask=mask).forward(image)

    phi = torch.tensor([0.0002, 0.001, 0.002, 0.003, 0.001, 0.002, 0.001], dtype=torch.float64)
    cov = torch.eye(7, dtype=torch.float64) * 1e-10
    modes = parameter_modes(render, phi, cov)
    # Independent symmetric differences, compared as an image covariance.
    eps = 1e-6
    j = torch.stack(
        [
            (render(phi + eps * d) - render(phi - eps * d)) / (2 * eps)
            for d in torch.eye(7, dtype=torch.float64)
        ]
    )
    torch.testing.assert_close(
        modes.flatten(1).T @ modes.flatten(1),
        j.flatten(1).T @ cov @ j.flatten(1),
        atol=1e-12,
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    "case", ["variance", "modeshape", "modetype", "modefinite", "mask", "empty"]
)
def test_invalid_noise(case):
    d = torch.ones(3, dtype=torch.float64)
    u = None
    kwargs = {}
    if case == "variance":
        d[0] = 0
    if case == "modeshape":
        u = torch.ones(2, 2, dtype=torch.float64)
    if case == "modetype":
        u = torch.ones(2, 3)
    if case == "modefinite":
        u = torch.full((2, 3), float("nan"), dtype=torch.float64)
    if case == "mask":
        kwargs["mask"] = torch.ones(3)
    if case == "empty":
        kwargs["mask"] = torch.zeros(3, dtype=torch.bool)
    with pytest.raises(ValueError):
        LowRankNoise(d, u, **kwargs)


def test_wrong_residual():
    with pytest.raises(ValueError):
        LowRankNoise(torch.ones(3)).apply(torch.ones(2))


@pytest.mark.parametrize("case", ["shape", "type", "finite", "symmetric", "psd", "empty"])
def test_invalid_parameter_covariance(case):
    p = torch.zeros(2, dtype=torch.float64)
    c = torch.eye(2, dtype=torch.float64)
    if case == "shape":
        c = c[:1]
    if case == "type":
        c = c.float()
    if case == "finite":
        p[0] = float("nan")
    if case == "symmetric":
        c[0, 1] = 0.5
    if case == "psd":
        c[0, 0] = -1
    if case == "empty":
        p = p[:0]
        c = c[:0, :0]
    with pytest.raises(ValueError):
        parameter_modes(lambda x: x, p, c)
