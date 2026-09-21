"""Scalar learning, baseline equivalence, analytic gradients and numerical failures."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gyrorestore import penalty as p
from gyrorestore.pnp import restore_pnp
from gyrorestore.pnp import schedule as pnp_schedule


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


def test_learned_multipliers_are_structurally_bounded_to_a_quarter_and_four():
    """The box is a hard limit, not a range training can leave.

    On real GyroBlur data the discrepancy optimum extrapolates to a multiplier near
    500, so this bound is short of it by roughly 125x and no theta reaches it. Pinned
    because the constraint is invisible at the call site -- `multipliers()` looks like a
    free parameter -- and because widening it is a deliberate change to what the
    plug-and-play line can express, not an implementation detail.
    """
    model = p.PenaltyHQS([nn.Identity()] * 3)
    with torch.no_grad():
        for theta in (-50.0, -8.0, -1.0, 0.0, 1.0, 8.0, 50.0):
            model.theta.fill_(theta)
            values = model.multipliers()
            assert torch.isfinite(values).all()
            assert (values >= 0.25).all() and (values <= 4.0).all(), (theta, values)
    with torch.no_grad():
        model.theta.fill_(0.0)
        torch.testing.assert_close(model.multipliers(), torch.ones(3))


def test_schedule_final_penalty_is_independent_of_sigma():
    """Re-deriving sigma moves the ladder's shape, not its endpoint.

    rhos = 0.23 * sigma^2 / levels^2 and the last level IS sigma, so the final-stage rho
    is 0.23 whatever sigma is. Any shift in the final data-to-prior balance therefore
    comes from the data weight 1/sigma^2 alone, which is why raising sigma does not lift
    the reachable multiplier range.
    """
    finals = {sigma: pnp_schedule(sigma, 8)[0][-1] for sigma in (0.005, 0.01, 0.02519, 0.05)}
    assert {round(float(v), 6) for v in finals.values()} == {0.23}, finals
