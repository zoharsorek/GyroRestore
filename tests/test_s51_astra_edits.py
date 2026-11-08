"""Analytic measure invariances for the opt-in mass-aware SAB intervention."""

import importlib.util
from pathlib import Path

import pytest
import torch

from gyrorestore.kernel_set import KernelSetEncoder
from gyrorestore.native_adapter import NativePMA

_SPEC = importlib.util.spec_from_file_location(
    "s51_astra_edits", Path(__file__).parents[1] / "examples/s51_astra_edits.py"
)
edits = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(edits)


def fixture():
    torch.manual_seed(5101)
    encoder = KernelSetEncoder(dim=8, heads=2, seeds=2, out=4, freqs=3).double().eval()
    d = torch.randn(2, 4, 5, 2, dtype=torch.float64)
    t = torch.randn(2, 5, dtype=torch.float64)
    m = torch.tensor([[0.1, 0.3, 0.2, 0.15, 0.25], [0.2, 0.1, 0.4, 0.2, 0.1]])
    return encoder, d, t, m.double()


def test_uniform_mass_parity_and_exact_restoration():
    encoder, d, t, m = fixture()
    m = torch.full_like(m, 0.2)
    original = encoder(d, t, m, (2, 2))
    weights = {k: v.clone() for k, v in encoder.state_dict().items()}
    with edits.mass_aware_encoder(encoder):
        torch.testing.assert_close(encoder(d, t, m, (2, 2)), original, atol=1e-12, rtol=1e-12)
    assert "forward" not in encoder.__dict__
    assert "forward" not in encoder.sab.__dict__
    assert torch.equal(encoder(d, t, m, (2, 2)), original)
    assert all(torch.equal(v, weights[k]) for k, v in encoder.state_dict().items())


def test_split_knot_preserves_mass_measure_through_sab_and_pma():
    encoder, d, t, m = fixture()
    # Duplicate the second knot; assign half its original mass to both copies.
    indices = torch.tensor([0, 1, 1, 2, 3, 4])
    split_m = m[:, indices].clone()
    split_m[:, 1:3] /= 2
    with edits.mass_aware_encoder(encoder):
        baseline = encoder(d, t, m, (2, 2))
        split = encoder(d[:, :, indices], t[:, indices], split_m, (2, 2))
    torch.testing.assert_close(split, baseline, atol=1e-12, rtol=1e-12)
    # Original SAB is not measure-aware: this is a real behavioral intervention.
    original = encoder(d, t, m, (2, 2))
    duplicated = encoder(d[:, :, indices], t[:, indices], split_m, (2, 2))
    assert (original - duplicated).abs().max() > 1e-7


def test_native_encoder_exception_restores_and_empty_mass_is_finite():
    native = NativePMA(detail=True).eval()
    encoder = native.encoder
    d = torch.zeros(1, 1, 3, 2)
    t = torch.zeros(1, 3)
    m = torch.zeros(1, 3)
    with pytest.raises(RuntimeError, match="probe"):
        with edits.mass_aware_encoder(encoder):
            assert torch.isfinite(encoder(d, t, m, (1, 1))).all()
            raise RuntimeError("probe")
    assert "forward" not in encoder.__dict__
    assert "forward" not in encoder.sab.__dict__
    with pytest.raises(ValueError, match="eval mode"):
        with edits.mass_aware_encoder(encoder.train()):
            pass


def test_invalid_mass_rejected_and_optional_mask_matches_padding():
    encoder, _, _, _ = fixture()
    x = torch.randn(2, 4, 8, dtype=torch.float64)
    mass = torch.ones(2, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="dimensions"):
        edits.mass_aware_sab(encoder.sab, x, mass[:, :3])
    for invalid in (-1.0, float("nan"), float("inf")):
        bad = mass.clone()
        bad[0, 0] = invalid
        with pytest.raises(ValueError, match="finite and nonnegative"):
            edits.mass_aware_sab(encoder.sab, x, bad)
    mask = torch.zeros_like(mass, dtype=torch.bool)
    mask[:, 0] = True
    zero_mass = mass.clone()
    zero_mass[:, 0] = 0
    # An explicit excluded key and a zero physical mass have identical attention.
    explicit = edits.mass_aware_sab(encoder.sab, x, mass, mask)
    implicit = edits.mass_aware_sab(encoder.sab, x, zero_mass)
    torch.testing.assert_close(explicit, implicit, atol=0, rtol=0)


def test_nested_context_preserves_outer_override_and_original_behavior():
    encoder, d, t, m = fixture()
    baseline = encoder(d, t, m, (2, 2))
    with edits.mass_aware_encoder(encoder):
        outer = encoder.forward
        expected = encoder(d, t, m, (2, 2))
        with edits.mass_aware_encoder(encoder):
            torch.testing.assert_close(encoder(d, t, m, (2, 2)), expected, atol=0, rtol=0)
        assert encoder.forward is outer
        assert "forward" not in encoder.sab.__dict__
        torch.testing.assert_close(encoder(d, t, m, (2, 2)), expected, atol=0, rtol=0)
    assert "forward" not in encoder.__dict__
    torch.testing.assert_close(encoder(d, t, m, (2, 2)), baseline, atol=0, rtol=0)


def test_native_pma_rejects_nonpositive_residual_bounds():
    for bound in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            NativePMA(bound=bound)
