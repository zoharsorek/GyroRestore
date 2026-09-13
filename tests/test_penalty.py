"""Scalar learning, baseline equivalence, analytic gradients and numerical failures."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gyrorestore import penalty as p
from gyrorestore.pnp import restore_pnp


class Prior(nn.Module):
    def forward(self, x):
        return 0.8 * x


def test_baseline_and_penalty_finite_difference(motion_case):
    model = p.PenaltyHQS([Prior(), Prior()], noise_sigma=0.03).double()
    image = torch.rand(1, *motion_case.shape, dtype=torch.float64)
    output = model(image, motion_case)
    fixed = restore_pnp(
        image,
        motion_case.forward,
        motion_case.adjoint,
        lambda x, sigma: 0.8 * x,
        noise_sigma=0.03,
        stages=2,
        mask=motion_case.mask[None],
    )
    torch.testing.assert_close(output, fixed.image, atol=1e-6, rtol=0)
    loss = output.square().sum()
    analytic = torch.autograd.grad(loss, model.theta)[0]
    numerical = []
    for index in range(2):
        values = []
        for delta in [1e-4, -1e-4]:
            with torch.no_grad():
                model.theta.zero_()
                model.theta[index] = delta
            values.append(float(model(image, motion_case).square().sum().detach()))
        numerical.append((values[0] - values[1]) / 2e-4)
    torch.testing.assert_close(
        analytic, torch.tensor(numerical, dtype=torch.float64), rtol=1e-3, atol=1e-6
    )
    result, records = model(image, motion_case, multiplier=1, diagnostics=True)
    torch.testing.assert_close(result, output, atol=1e-6, rtol=0)
    assert len(records) == 2


def test_contract_and_failures(motion_case, monkeypatch):
    with pytest.raises(ValueError, match="denoisers"):
        p.PenaltyHQS([])
    model = p.PenaltyHQS([Prior()]).double()
    image = torch.ones(1, *motion_case.shape, dtype=torch.float64)
    with pytest.raises(ValueError, match="grayscale"):
        model(image * float("nan"), motion_case)
    with pytest.raises(ValueError, match="multiplier"):
        model(image, motion_case, multiplier=0)
    monkeypatch.setattr(p, "conjugate_gradient", lambda *a, **k: SimpleNamespace(converged=False))
    with pytest.raises(RuntimeError, match="converge"):
        model(image, motion_case)
    monkeypatch.setattr(
        p,
        "conjugate_gradient",
        lambda *a, **k: SimpleNamespace(converged=True, image=image * float("nan")),
    )
    with pytest.raises(RuntimeError, match="denoiser output"):
        model(image, motion_case)
