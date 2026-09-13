"""G2/G3: independent ODE projection and independent nuisance trials."""

import numpy as np
import pytest

from gyrorestore.validation import (
    covariance_trial,
    directional_mtf,
    physics_trial,
    reference_rotations,
)


def test_reference_constant_axis_analytic():
    times = np.linspace(0, 0.2, 9)
    rotations = reference_rotations(times, lambda t: np.array([0, 0, 2.0]))
    for time, rotation in zip(times, rotations, strict=True):
        angle = 2 * time
        expected = [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
        np.testing.assert_allclose(rotation, expected, atol=1e-10)


def test_independent_curved_motion_gates():
    result = physics_trial()
    assert result["reference_relative_change"] < 1e-6
    for row in result["quadrature"]:
        assert row["trajectory_p95_pixels"] <= 0.5
        assert row["trajectory_median_pixels"] <= 0.25
    assert result["quadrature"][-1]["relative_rms"] <= 1e-3
    assert result["hardware_validation"] == "unavailable"


def test_independent_small_error_covariance_and_coverage():
    result = covariance_trial(trials=4096, seed=82)
    assert result["calibration_covariance_relative_error"] <= 0.10
    assert abs(result["marginal_95_coverage"] - 0.95) <= 0.05
    assert result["coverage_trial_standard_error"] > 0
    assert result == covariance_trial(trials=4096, seed=82)
    with pytest.raises(ValueError):
        covariance_trial(trials=1)


def test_directional_mtf_two_impulses():
    kernel = np.array([[0.5, 0, 0.5]])
    frequencies = np.array([0, 0.125, 0.25, 0.5])
    np.testing.assert_allclose(
        directional_mtf(kernel, frequencies, 0), np.abs(np.cos(2 * np.pi * frequencies)), atol=1e-15
    )
    np.testing.assert_allclose(directional_mtf(kernel, frequencies, np.pi / 2), 1, atol=1e-15)
    with pytest.raises(ValueError):
        directional_mtf(-kernel, frequencies, 0)


def test_independent_integrator_failure_is_explicit(monkeypatch):
    from types import SimpleNamespace

    from gyrorestore import validation

    monkeypatch.setattr(validation, "solve_ivp", lambda *a, **k: SimpleNamespace(success=False))
    with pytest.raises(ValueError, match="converge"):
        reference_rotations(np.array([0.1]), lambda t: np.zeros(3))
