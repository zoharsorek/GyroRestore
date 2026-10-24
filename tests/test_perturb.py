import math
import random

import torch

from gyrorestore import perturb
from gyrorestore.perturb import Perturbation


def test_zero_perturbation_is_identity():
    rates, k = torch.randn(20, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64)
    p = Perturbation()
    r, k2, nuisance = perturb.model_inputs(rates, k, p)
    assert torch.equal(r, rates) and torch.equal(k2, k) and not nuisance.any()
    assert torch.equal(perturb.world_rates(rates, p), rates)
    image = torch.rand(3, 16, 20)
    assert torch.equal(perturb.add_object(image, p), image)


def test_model_inputs_apply_each_term():
    rates = torch.zeros(4000, 3, dtype=torch.float64)
    k = torch.tensor([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]], dtype=torch.float64)
    p = Perturbation(t_d=0.004, bias=(0.1, 0.2, 0.3), white=True, pivot=(5.0, -3.0), focal=1.02)
    gen = torch.Generator().manual_seed(0)
    r, k2, nuisance = perturb.model_inputs(rates, k, p, gen)
    assert torch.allclose(r.std(0), torch.tensor(perturb.WHITE_STD, dtype=torch.float64), rtol=0.1)
    assert torch.allclose(k2[0, 0], torch.tensor(102.0, dtype=torch.float64))
    assert float(k2[0, 2]) == 55.0 and float(k2[1, 2]) == 37.0
    assert float(nuisance[0]) == 0.004 and nuisance[1:4].tolist() == [0.1, 0.2, 0.3]
    assert torch.equal(perturb.world_rates(rates + 1, Perturbation(ois=0.5)), rates + 0.5)


def test_sample_ranges_and_clean_rate():
    rng = random.Random(0)
    draws = [perturb.sample(rng, 1080, 1920) for _ in range(2000)]
    clean = sum(d == Perturbation() for d in draws) / len(draws)
    assert abs(clean - perturb.CLEAN_P) < 0.03
    assert all(abs(d.t_d) <= 0.020 + 1e-12 and abs(d.focal - 1) <= 0.02 for d in draws)
    assert all(0.3 <= d.ois <= 1 for d in draws)
    far = 500 * 1080 / 1920
    assert all(abs(d.pivot[0]) <= max(far, 0.05 * 1080) for d in draws)


def test_object_moves_inside_mask_only():
    image = torch.rand(3, 128, 128)
    obj = {"centre": (64.0, 64.0), "radii": (24.0, 24.0), "angle": 0.0, "direction": 0.0,
           "length": 10.0}  # fmt: skip
    out = perturb.add_object(image, Perturbation(obj=obj))
    m = perturb.object_mask(Perturbation(obj=obj), 128, 128)
    assert float(m[64, 64]) > 0.99 and float(m[0, 0]) < 1e-3
    assert torch.allclose(out[:, :4, :4], image[:, :4, :4], atol=1e-4)
    assert (out[:, 56:72, 56:72] - image[:, 56:72, 56:72]).abs().mean() > 0.05
    assert math.isclose(float(out.mean()), float(image.mean()), abs_tol=0.02)
