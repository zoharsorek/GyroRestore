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
