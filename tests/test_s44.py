"""§44 comparison uses a vector norm, including zero-reference protection."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s44_compute_smoke import preprocessing_metrics, preprocessing_passes, relative_l2  # noqa: E402


def test_relative_l2_has_independent_norm_reference():
    ref = torch.tensor([3.0, 4.0])
    assert relative_l2(torch.tensor([6.0, 8.0]), ref) == 1
    assert relative_l2(ref, ref) == 0
    assert relative_l2(torch.tensor([1e-8]), torch.zeros(1)) == pytest.approx(1)


def test_mask_difference_fails_even_when_all_continuous_channels_agree():
    reference = {"inputs_h": torch.ones(9, 4, 4), "sigma_n": torch.tensor(0.01)}
    changed = {"inputs_h": reference["inputs_h"].clone(), "sigma_n": reference["sigma_n"]}
    assert preprocessing_passes(preprocessing_metrics(changed, reference))
    changed["inputs_h"][8, 0, 0] -= 1 / 16
    metrics = preprocessing_metrics(changed, reference)
    assert metrics["residual_relative_l2"] == 0
    assert not preprocessing_passes(metrics)
