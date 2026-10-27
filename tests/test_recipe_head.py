import math
import random
from dataclasses import asdict

import numpy as np
import torch

from gyrorestore import perturb
from gyrorestore.recipe_head import FIELDS, SD, RecipeHead, labels, to_correction


def _batch(n=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    inputs = torch.rand(n, 9, 24, 32, generator=g)
    return inputs, torch.full((n,), 0.02), torch.randn(n, 3, 64, generator=g) * 0.3


def test_identity_at_init_and_bounded():
    torch.manual_seed(0)
    model = RecipeHead(widths=(4, 8, 8, 8), gyro_width=8, hidden=16)
    assert torch.equal(model(*_batch()), torch.zeros(3, len(FIELDS)))
    with torch.no_grad():
        model.out.bias.fill_(100.0)
    assert model(*_batch()).max() <= 3.0


def test_labels_round_trip_to_physical_units():
    p = perturb.Perturbation(t_d=0.004, bias=(0.01, -0.02, 0.0), ois=0.5, pivot=(30.0, -12.0))
    d = asdict(p) | {"dr": (0.001, 0.0, -0.002)}
    c = to_correction(labels(d))
    assert math.isclose(c["t_d"], 0.004, rel_tol=1e-6) and math.isclose(
        c["log_ois"], math.log(0.5), rel_tol=1e-6
    )
    np.testing.assert_allclose(c["bias"], (0.01, -0.02, 0.0), atol=1e-8)
    np.testing.assert_allclose(c["pivot"], (30.0, -12.0), rtol=1e-6)
    np.testing.assert_allclose(c["dr"], (0.001, 0.0, -0.002), atol=1e-9)
    assert torch.equal(labels(asdict(perturb.Perturbation())), torch.zeros(10))  # no dr key: 0


def test_sd_matches_the_table_draw():
    """The hard-coded SDs vs a fresh seeded Monte Carlo of s30_table.draw_of's distribution."""
    rows = []
    for i in range(20000):
        rng = random.Random(f"sd-check-{i}")
        k = rng.uniform(0, 1.5)
        p = perturb.scale(perturb.sample(rng, 1280, 720, clean=False), k)
        rows.append(labels(asdict(p))[:7].numpy())  # dr is analytic (fork A's draw)
    sd = np.asarray(rows).std(0)
    np.testing.assert_allclose(sd, 1.0, rtol=0.03)
    assert len(SD) == len(FIELDS)
