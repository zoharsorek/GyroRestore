"""Independent translation, directional spectrum and finite-difference checks."""

import numpy as np
import pytest
import torch

from gyrorestore.spectral_operator import patch_psd_loss, render_region


def test_render_translation_and_gradient():
    image = torch.arange(49, dtype=torch.double).reshape(1, 7, 7)
    h = torch.eye(3, dtype=torch.double)[None].requires_grad_()
    with torch.no_grad():
        h[0, 0, 2] = 0.25
    a = torch.ones(1, 7, 7, dtype=torch.double, requires_grad=True)
    result, valid = render_region(image, h, a, (1, 1, 4, 4))
    torch.testing.assert_close(result, image[:, 1:5, 1:5] + 0.25)
    assert valid.all()
    assert torch.autograd.gradcheck(
        lambda hh, aa: render_region(image, hh, aa, (1, 1, 2, 2))[0], (h, a), eps=1e-6, atol=1e-5
    )
    h2 = h.detach().clone()
    h2[0, 0, 2] = 100
    result, valid = render_region(image, h2, a, (1, 1, 4, 4))
    assert not valid.any() and result.count_nonzero() == 0
    with pytest.raises(ValueError):
        render_region(image, h, a[:, :-1], (1, 1, 4, 4))


def test_psd_numpy_reference_direction_and_gradient():
    rng = np.random.default_rng(62)
    a, b = rng.random((1, 8, 8)), rng.random((1, 8, 8))
    window = np.outer(np.hanning(8), np.hanning(8))
    window /= np.sqrt(np.mean(window**2))

    def reference(x):
        return np.log1p(np.abs(np.fft.fft2((x - x.mean()) * window, norm="ortho")) ** 2 / 1e-4)

    expected = np.abs(reference(a) - reference(b)).mean()
    x = torch.tensor(a, requires_grad=True)
    y = torch.tensor(b)
    mask = torch.ones(8, 8, dtype=torch.bool)
    loss = patch_psd_loss(x, y, mask, sizes=(8,))
    assert float(loss.detach()) == pytest.approx(expected, abs=1e-12)
    assert torch.autograd.gradcheck(lambda t: patch_psd_loss(t, y, mask, sizes=(8,)), (x,))
    assert patch_psd_loss(x, x, mask, sizes=(8,)) == 0
    stripe = torch.arange(8, dtype=torch.double).sin()[None, None].expand(1, 8, 8)
    assert patch_psd_loss(stripe, stripe.transpose(1, 2), mask, sizes=(8,)) > 0.1
    for kwargs in [dict(floor=0), dict(sizes=(9,))]:
        with pytest.raises(ValueError):
            patch_psd_loss(x, y, mask, **kwargs)
    with pytest.raises(ValueError):
        patch_psd_loss(x, y, ~mask, sizes=(8,))


def test_render_matches_existing_spatial_operator_on_valid_interior():
    from gyrorestore.spatial_blur import SpatialMotionBlur

    torch.manual_seed(62)
    image = torch.rand(3, 12, 13, dtype=torch.double)
    poses = torch.eye(3, dtype=torch.double).repeat(3, 1, 1)
    poses[:, 0, 2] = torch.tensor([-0.3, 0.2, 0.4])
    poses[:, 1, 2] = torch.tensor([0.4, -0.1, 0.2])
    poses[0, 2, 0] = 0.001
    mass = torch.ones(3, dtype=torch.double) / 3
    alpha = torch.randn(3, 12, 13, dtype=torch.double).softmax(0)
    op = SpatialMotionBlur(poses, mass, alpha, (12, 13))
    rendered, valid = render_region(image, poses, alpha, (2, 3, 7, 7))
    assert valid.all()
    torch.testing.assert_close(rendered, op.forward(image)[:, 2:9, 3:10], atol=1e-12, rtol=0)
