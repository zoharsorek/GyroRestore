"""Direct-fit bounds and recovery on an independently specified translation."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s64_direct_operator import DirectCorrection, fit, masked_mse

from gyrorestore.spectral_operator import render_region


def test_correction_limits_and_exposure_support():
    model = DirectCorrection(3, wide=True, exposure=True)
    with torch.no_grad():
        model.raw.fill_(100)
        model.logits.copy_(torch.tensor([-100.0, 0.0, 100.0]))
    value = model()
    assert value[4] == 0 and torch.all(value[5:7] <= 6)
    assert torch.all(value[:4] <= 3)
    mass = torch.tensor([0.5, 0.0, 0.5])
    a = model.weights(mass, (4, 5))
    torch.testing.assert_close(a.sum(0), torch.ones(4, 5))
    assert a[1].count_nonzero() == 0
    torch.testing.assert_close(a[:, 0, 0], torch.tensor([0.2, 0.0, 0.8]))


def test_fit_recovers_known_subpixel_translation():
    y, x = torch.meshgrid(torch.arange(9.0), torch.arange(10.0), indexing="ij")
    # Independent affine intensity ramps have exact bilinear interpolation.
    image = torch.stack((x / 10, y / 10))
    target = image[:, 2:7, 2:7] + torch.tensor([0.06, -0.04])[:, None, None]
    model = DirectCorrection(1)
    mask = torch.ones(5, 5, dtype=torch.bool)

    def objective(model):
        correction = model()
        pose = torch.eye(3)[None]
        pose[0, 0, 2] = correction[1]
        pose[0, 1, 2] = correction[2]
        rendered, valid = render_region(image, pose, torch.ones(1, 9, 10), (2, 2, 5, 5))
        assert valid.all()
        loss = masked_mse(rendered, target, mask)
        return loss, dict(pixel_mse=loss)

    history = fit(model, objective, 100)
    assert min(r["objective"] for r in history) < history[0]["objective"] * 1e-4
    torch.testing.assert_close(
        model()[1:3], torch.tensor([0.6, -0.4], dtype=torch.double), atol=0.007, rtol=0
    )
