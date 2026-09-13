import math

import pytest
import torch

from gyrorestore.metrics import image_metrics


def test_fixed_mask_no_clipping_and_perfect_match():
    prediction = torch.tensor([0.0, 2.0, 100.0])
    reference = torch.zeros(3)
    mask = torch.tensor([True, True, False])
    metrics = image_metrics(prediction, reference, mask)
    assert metrics["mse"] == 2
    assert metrics["psnr_db"] == pytest.approx(-10 * math.log10(2))
    assert image_metrics(reference, reference, mask) == {"mse": 0.0, "psnr_db": None}


@pytest.mark.parametrize(
    "prediction,mask",
    [
        (torch.zeros(2), torch.ones(3, dtype=torch.bool)),
        (torch.zeros(3), torch.ones(3)),
        (torch.zeros(3), torch.zeros(3, dtype=torch.bool)),
        (torch.tensor([0.0, 0.0, float("nan")]), torch.ones(3, dtype=torch.bool)),
    ],
)
def test_invalid_metrics(prediction, mask):
    with pytest.raises(ValueError):
        image_metrics(prediction, torch.zeros(3), mask)
