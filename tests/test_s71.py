"""019 §71 Phase 0 mechanics: Hann WOLA identity and the local blur spectrum's zeros."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s71_phase0 as p  # noqa: E402

from gyrorestore.operator import MotionBlur  # noqa: E402


def _two_pose(shift):
    poses = torch.eye(3).repeat(2, 1, 1)
    poses[1, 0, 2] = shift  # x-translation by `shift` px
    return MotionBlur(poses, torch.tensor([0.5, 0.5]), (128, 128))


def test_wola_is_identity_with_an_all_pass_band():
    op = _two_pose(0.0)  # |H|² = 1 everywhere: nothing is below any band
    image = torch.rand(3, 128, 128)
    assert p.nullband(image, op, -1.0, (128, 128), "cpu").abs().max() < 1e-12  # empty band
    # all-pass: rho huge → every bin is in the band → projection returns the image
    assert torch.allclose(p.nullband(image, op, 1e9, (128, 128), "cpu"), image, atol=1e-5)


def test_two_pose_spectrum_zero_at_half_period():
    op = _two_pose(4.0)  # |H(f)|² = cos²(π f_x 4): zero at f_x = 1/8 → bin 8 of 64
    spec = p.local_spectra(op, [(64, 64)], (128, 128), "cpu")[0]
    assert abs(float(spec[0, 0]) - 1) < 1e-9
    assert float(spec[0, 8]) < 1e-12 and float(spec[8, 0]) > 0.99


def test_phase1_w_step_matches_brute_force():
    import s71_phase1 as q

    v = torch.linspace(-0.6, 0.6, 241)
    for beta in (1.0, 8.0, 256.0):
        w = q.w_step(v, beta).double()
        grid = torch.linspace(-0.7, 0.7, 140001, dtype=torch.float64)
        cost = grid.abs()[None] ** (2 / 3) + beta / 2 * (grid[None] - v.double()[:, None]) ** 2
        best = cost.min(1).values
        got = w.abs() ** (2 / 3) + beta / 2 * (w - v.double()) ** 2
        assert (got - best).max() < 1e-6


def test_phase1_gradient_adjoint():
    import s71_phase1 as q

    x, gx, gy = torch.rand(3, 20, 24), torch.rand(3, 20, 24), torch.rand(3, 20, 24)
    dx, dy = q.grad(x)
    lhs = (dx * gx).sum() + (dy * gy).sum()
    assert abs(float(lhs - (x * q.grad_t(gx, gy)).sum())) < 1e-4


def test_phase1_rolloff_is_identity_when_nothing_is_attenuated():
    import s71_phase1 as q

    for n in (128, 384):  # 384 = the crops; neither is a whole number of strides
        poses = torch.eye(3).repeat(2, 1, 1)
        op = MotionBlur(poses, torch.tensor([0.5, 0.5]), (n, n))  # |H|² = 1 ≥ 100ρ → W = 1
        x, y = torch.rand(3, n, n), torch.rand(3, n, n)
        assert torch.allclose(q.null_rolloff(x, y, op, 1e-3, (n, n), "cpu"), x, atol=1e-5)
