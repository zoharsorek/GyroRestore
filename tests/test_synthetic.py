import pytest
import torch

from gyrorestore.synthetic import make_example


def test_reproducible_independent_rendering_and_noise():
    a = make_example(1, size=12)
    b = make_example(1, size=12)
    c = make_example(2, size=12)
    torch.testing.assert_close(a.observed, b.observed, atol=0, rtol=0)
    assert not torch.equal(a.sharp, c.sharp)
    assert not torch.equal(a.observed, a.operator.forward(a.sharp))
    # The observation mask belongs to the likelihood; the prior retains camera pixels.
    assert a.observed[0, ~a.operator.mask].count_nonzero() > 0
    assert 0 <= a.sharp.min() <= a.sharp.max() <= 1
    assert a.variance.min() > 0


def test_renderer_convergence():
    a = make_example(3, size=12, render_samples=65)
    b = make_example(3, size=12, render_samples=257)
    # Identical random noise; only the independent exposure integration differs.
    assert (a.observed - b.observed).abs().max() < 1e-4


def test_uncertainty_modes_use_pilot_and_same_diagonal():
    sample = make_example(3, size=12)
    base = sample.noise(sample.observed, "none")
    diagonal = sample.noise(sample.observed, "diagonal")
    structured = sample.noise(sample.observed, "structured")
    torch.testing.assert_close(
        diagonal.variance, structured.variance + structured.modes.square().sum(0)
    )
    assert torch.isfinite(structured.nll(sample.observed))
    assert not torch.allclose(base.apply(sample.observed), structured.apply(sample.observed))
    with pytest.raises(ValueError):
        sample.noise(sample.observed, "other")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"size": 11},
        {"noise_std": 0},
        {"gyro_std": -1},
        {"render_samples": 2},
        {"noise_std": float("nan")},
        {"gyro_std": float("inf")},
    ],
)
def test_invalid_synthetic_configuration(kwargs):
    args = {"seed": 0}
    args.update(kwargs)
    with pytest.raises(ValueError):
        make_example(**args)
