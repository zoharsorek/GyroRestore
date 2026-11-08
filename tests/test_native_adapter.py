"""Native residual identity, bounds, permutation invariance and gradient mechanics."""

import pytest
import torch

from gyrorestore.native_adapter import NativePMA


@pytest.mark.parametrize("detail", [False, True])
def test_native_pma(detail):
    torch.manual_seed(47)
    model = NativePMA(bound=0.75, detail=detail)
    d = torch.randn(1, 6, 11, 2)
    t = torch.linspace(0, 1, 11)[None]
    mass = torch.ones(1, 11) / 11
    image = torch.randn(1, 3, 24, 32)
    field = torch.randn(1, 16, 12, 16, requires_grad=True)
    args = (d, t, mass, image, field, (2, 3))
    delta = model(*args)
    assert delta.shape == field.shape
    assert torch.equal(field + delta, field)
    (field + delta).square().mean().backward()
    assert model.residual[-1].weight.grad.norm() > 0
    with torch.no_grad():
        model.residual[-1].weight.normal_(0, 0.2)
    model.zero_grad()
    delta = model(*args)
    assert delta.abs().max() <= 0.75
    perm = torch.randperm(11)
    other = model(d[:, :, perm], t[:, perm], mass[:, perm], image, field, (2, 3))
    torch.testing.assert_close(delta, other, atol=1e-6, rtol=1e-5)
    delta.square().mean().backward()
    assert model.encoder.embed[0].weight.grad.norm() > 0
    assert model.image[0].weight.grad.norm() > 0
    assert field.grad.norm() > 0


def test_detail_branch_retains_equal_mean_edge_orientation():
    torch.manual_seed(47)
    stripe = (torch.arange(64) // 4 % 2).float()
    vertical = stripe[None, None, None, :].expand(1, 3, 64, 64)
    horizontal = vertical.transpose(-1, -2)
    coarse = NativePMA()
    torch.testing.assert_close(
        coarse.image_features(vertical, (2, 2)),
        coarse.image_features(horizontal, (2, 2)),
        atol=0,
        rtol=0,
    )
    detailed = NativePMA(detail=True)
    a = detailed.image_features(vertical, (2, 2))
    b = detailed.image_features(horizontal, (2, 2))
    assert (a - b).abs().max() > 1e-4
    a.square().mean().backward()
    assert detailed.image[0].weight.grad.norm() > 0
