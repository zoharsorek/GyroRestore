"""019 §9E end-to-end RecipeNet: crop H, step-0 = A2, bounds, checkpointed unroll, bootstrap."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from recipe_e2e import (  # noqa: E402
    BOUND,
    GYRO_SAMPLES,
    RecipeNet,
    a2_base,
    cluster_bootstrap,
    reading,
    spread,
    stability,
    unroll,
)

from gyrorestore.drunet import DRUNet  # noqa: E402
from gyrorestore.geometry import exposure_homographies  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.unrolled import Unrolled  # noqa: E402


def geometry_fixture():
    times = torch.linspace(0, 0.05, 11, dtype=torch.float64)
    rates = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float64).expand(11, 3).clone()
    k = torch.tensor([[150.0, 0, 64], [0, 150.0, 48], [0, 0, 1]], dtype=torch.float64)
    return times, rates, k


def homographies(k, recipe):
    times, rates, _ = geometry_fixture()
    return exposure_homographies(times, rates, k, 0.01, 0.04, samples=9,
                                 nuisance=recipe[:7], translation=recipe[7:])  # fmt: skip


def test_crop_h_equals_the_window_of_the_full_h_on_interior_pixels():
    _, _, k = geometry_fixture()
    recipe = a2_base() + torch.tensor([0.002, 0.01, -0.02, 0.005, 0.004, -0.003, 0.002,
                                       0.02, -0.01, 0.03], dtype=torch.float64)  # fmt: skip
    x = torch.rand(3, 96, 128, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    full = MotionBlur(*homographies(k, recipe), (96, 128)).forward(x)
    top, left, size = 20, 40, 40
    kc = k.clone()
    kc[0, 2] -= left
    kc[1, 2] -= top
    op = MotionBlur(*homographies(kc, recipe), (size, size))
    crop = op.forward(x[:, top : top + size, left : left + size].contiguous())
    window = full[:, top : top + size, left : left + size]
    assert op.mask.sum() > 100
    assert torch.allclose(crop[:, op.mask], window[:, op.mask], atol=1e-10)


def test_step_zero_is_exactly_a2_and_outputs_are_bounded():
    sd = spread()
    net = RecipeNet(sd)
    image, gyro = torch.rand(2, 3, 32, 48), torch.rand(2, 3 * GYRO_SAMPLES)
    assert torch.equal(net(image, gyro), a2_base().expand(2, -1))
    with torch.no_grad():
        net.head[-1].bias.fill_(100.0)
    out = net(image, gyro)
    assert torch.all((out - a2_base()).abs() <= BOUND * sd + 1e-12)


def test_spread_has_ten_positive_components():
    sd = spread()
    assert sd.shape == (10,) and torch.all(sd > 0)


def test_checkpointed_unroll_matches_plain_value_and_gradient():
    torch.manual_seed(0)
    prior = DRUNet(3, widths=(4, 8, 8, 8), blocks=2)
    model = Unrolled(prior, iterations=3, cg_steps=4, features=1, floor=0.03).double().eval()
    model.requires_grad_(False)
    _, _, k = geometry_fixture()
    y = torch.rand(3, 32, 32, dtype=torch.float64)
    results = []
    for use in (False, True):
        recipe = a2_base().clone().requires_grad_(True)
        h, w = homographies(k, recipe)
        op = MotionBlur(h, w, (32, 32), mask=torch.ones(32, 32, dtype=torch.bool))
        out = unroll(model, y, 0.03, op, torch.ones(3, 32, 32, dtype=torch.float64), None, use)
        out.square().sum().backward()
        results.append((out.detach(), recipe.grad.clone()))
    assert torch.allclose(results[0][0], results[1][0])
    assert torch.allclose(results[0][1], results[1][1], rtol=1e-8, atol=1e-12)


def test_cluster_bootstrap_and_reading():
    videos = [v for v in "abcdefghij" for _ in range(2)]
    gains = [0.5 + 0.05 * i for i in range(20)]
    delta, ci = cluster_bootstrap(videos, gains)
    assert delta == pytest.approx(np.mean(gains)) and ci[0] > 0 and reading(delta, ci) == "PASS"
    assert reading(0.29, [0.1, 0.5]) == "FAIL" and reading(0.5, [-0.1, 1.0]) == "FAIL"


def test_stability_label():
    assert not stability([3, 3, 2, 2, 1, 1], [0, 0, 0, 0, 0, 0])["unstable"]
    assert stability([1, 1, 2, 2, 3, 3], [0] * 6)["loss_rising"]
    assert stability([3, 3, 2, 2, 1, 1], [0, 0, 0, 0, 1, 1])["saturated"]
