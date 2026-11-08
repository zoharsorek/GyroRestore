"""Analytic physical-unit and non-cancellation checks for operator trust costs."""

import pytest
import torch

from gyrorestore.operator_constraints import displacement_penalty


def fixture():
    h = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    h[:, 0, 2] = torch.tensor([-2.0, 0.0, 2.0])
    w = torch.tensor([0.25, 0.5, 0.25], dtype=h.dtype)
    a = w[:, None, None].expand(3, 5, 7).clone()
    return h, w, a


def test_translation_cost_units_gradient_and_detached_anchor():
    ref, w, a = fixture()
    ref.requires_grad_()
    delta = torch.tensor([3.0, 4.0], dtype=ref.dtype, requires_grad=True)
    h = ref.detach().clone()
    h[:, :2, 2] += delta
    result = displacement_penalty(h, ref, a, w, (5, 7), grid=3)
    torch.testing.assert_close(result["geometry_px2"], delta.new_tensor(25.0))
    result["geometry_px2"].backward()
    torch.testing.assert_close(delta.grad, delta.new_tensor([6.0, 8.0]))
    assert ref.grad is None


def test_symmetric_reweighting_cannot_hide_behind_zero_centroid():
    ref, w, a = fixture()
    a[:] = a.new_tensor([0.5, 0.0, 0.5])[:, None, None]
    a.requires_grad_()
    result = displacement_penalty(ref, ref, a, w, (5, 7), grid=3)
    assert result["geometry_px2"] == 0
    torch.testing.assert_close(result["exposure_px2"], a.new_tensor(1.0))
    result["exposure_px2"].backward()
    assert a.grad.abs().sum() > 0


def test_identity_scale_invariance_and_invalid_inputs():
    ref, w, a = fixture()
    result = displacement_penalty(ref * 2, ref, a, w, (5, 7))
    assert result["geometry_px2"] == result["exposure_px2"] == 0
    with pytest.raises(ValueError, match="grid"):
        displacement_penalty(ref, ref, a, w, (5, 7), grid=1)
    with pytest.raises(ValueError, match="match"):
        displacement_penalty(ref, ref, a[:2], w, (5, 7))
    with pytest.raises(ValueError, match="masses"):
        displacement_penalty(ref, ref, a, w * 2, (5, 7))
    with pytest.raises(ValueError, match="weights"):
        displacement_penalty(ref, ref, a * 2, w, (5, 7))
    ref[:, 2, 2] = -1
    with pytest.raises(ValueError, match="behind"):
        displacement_penalty(ref, ref, a, w, (5, 7))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS host required")
def test_mps_weights_to_double_cpu_geometry_preserve_gradients():
    ref, w, a = fixture()
    a[:] = a.new_tensor([0.4, 0.2, 0.4])[:, None, None]
    a = a.float().to("mps").requires_grad_()
    result = displacement_penalty(ref, ref, a, w, (5, 7), grid=3)
    result["exposure_px2"].backward()
    assert a.grad is not None and torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
