"""§37 fresh-input contract, matched order, and directional gradient diagnostic."""

import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s37_recipe_isolation import (  # noqa: E402
    ACTIVE,
    CONFIG,
    fresh_perturbation,
    gradient_stats,
    order,
)

from gyrorestore.perturb import Perturbation  # noqa: E402
from gyrorestore.recipe_head import labels  # noqa: E402


def test_fresh_errors_preserve_every_nuisance_and_are_reproducible():
    original = Perturbation(white=0.8, pivot=(4.0, 7.0), focal=1.02, obj={"length": 12.0}, ois=1.0)
    fresh = fresh_perturbation(original, 17)
    assert fresh == fresh_perturbation(original, 17)
    assert fresh != fresh_perturbation(original, 18)
    for key, value in asdict(original).items():
        if key not in {"t_d", "bias", "dr"}:
            assert asdict(fresh)[key] == value
    assert labels(asdict(fresh))[list(ACTIVE)].abs().max() <= CONFIG["bound"]


def test_order_visits_each_frame_once_per_cycle_and_matches_between_arms():
    stream = order(16, 500)
    assert stream == order(16, 500)
    for start in range(0, 480, 16):
        assert sorted(stream[start : start + 16]) == list(range(16))


def test_gradient_diagnostic_detects_opposed_objectives_without_populating_grads():
    head = torch.nn.Linear(1, 1, bias=False)
    value = head(torch.ones(1, 1)).sum()
    measured = gradient_stats(value, -2 * value, head)
    assert measured["gradient_cosine"] == -1.0
    assert measured["image_gradient_norm"] == 2 * measured["calibration_gradient_norm"]
    assert head.weight.grad is None
