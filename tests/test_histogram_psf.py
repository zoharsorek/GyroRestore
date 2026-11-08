"""Convolution sign, zero boundaries and transpose independent of FFT implementation."""

import pytest
import torch
from torch.nn import functional as F

from gyrorestore.histogram_psf import KernelBlur, histogram_psf


def test_fft_forward_and_transpose_match_dense_spatial_convolution():
    torch.manual_seed(60)
    k = torch.rand(3, 5, dtype=torch.float64)
    k /= k.sum()
    op = KernelBlur(k, (11, 13))
    x = torch.randn(2, 11, 13, dtype=k.dtype, requires_grad=True)
    expected = (
        F.conv2d(
            x[None], k.flip((0, 1))[None, None].expand(2, 1, -1, -1), padding=(1, 2), groups=2
        )[0]
        * op.mask
    )
    torch.testing.assert_close(op.forward(x), expected, atol=1e-14, rtol=1e-14)
    v = torch.randn_like(x)
    adj = torch.autograd.grad((expected * v).sum(), x)[0]
    torch.testing.assert_close(op.adjoint(v), adj, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("legacy", [False, True])
def test_histogram_translation_sign_mass_and_no_wrap(legacy):
    h = torch.eye(3, dtype=torch.float64)[None]
    h[0, 0, 2] = 3
    k, meta = histogram_psf(h, torch.ones(1), (1000, 760), legacy_bins=legacy)
    assert k[32, 29] == 1 and k.sum() == 1 and meta["clipped_mass"] == 0
    op = KernelBlur(k, (80, 90))
    x = torch.zeros(1, 80, 90, dtype=k.dtype)
    x[0, 40, 45] = 1
    out = op.forward(x)
    assert abs(out[0, 40, 42] - 1) < 1e-14
    assert out[:, :, 70:].abs().max() < 1e-14


def test_invalid_kernel():
    with pytest.raises(ValueError):
        KernelBlur(torch.ones(2, 2), (10, 10))
    with pytest.raises(ValueError):
        KernelBlur(torch.ones(3, 3), (10, 10))
    with pytest.raises(ValueError):
        KernelBlur(torch.ones(3, 3) / 9, (2, 2))
