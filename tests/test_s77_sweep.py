"""019 §77 E2: cell grid and the scale perturbation's identity (no data needed)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s77_sweep  # noqa: E402
from s75a_nullband import perturb  # noqa: E402


def test_cells():
    c = s77_sweep.cells()
    assert len(c) == 10 * 4 + 2 and len(set(c)) == len(c)
    assert "s1.00|none|y" in c and "t8ms|pg|y" in c and "s1.00|none|objects" in c


def test_scale_identity_and_restore():
    th = torch.linspace(0, 0.02, 9, dtype=torch.float64)
    h = torch.eye(3, dtype=torch.float64).repeat(9, 1, 1)
    h[:, 0, 2], h[:, 1, 2] = 40 * th, -15 * th  # a translation path
    h[:, 0, 1] = th
    one = s77_sweep.perturb_scale(h, 1.0, perturb)
    assert torch.allclose(one, h, atol=1e-9)
    assert torch.allclose(s77_sweep.perturb_scale(h, 1.15, perturb), perturb(h), atol=1e-12)
    import s75a_nullband

    assert s75a_nullband.SCALE == 1.15  # restored


def test_pg_observe_matches_rsblur_in_distribution_and_is_deterministic():
    import numpy as np

    from gyrorestore import rsblur

    mats = rsblur.matrices()
    draw = rsblur.sample(np.random.default_rng(7))
    hx = torch.full((3, 96, 96), 0.3)
    hx[:, :, 48:] = 0.05
    a = s77_sweep.pg_observe(hx, draw, mats, 11)
    assert torch.equal(a, s77_sweep.pg_observe(hx, draw, mats, 11))
    ref = torch.stack([rsblur.synthesize(hx.permute(1, 2, 0), torch.zeros(96, 96, 3), draw, mats,
                                         torch.Generator().manual_seed(k), noise=True)
                       for k in range(40)])  # fmt: skip
    ours = torch.stack([s77_sweep.pg_observe(hx, draw, mats, k).permute(1, 2, 0)
                        for k in range(40)])  # fmt: skip
    for half in (slice(0, 48), slice(48, 96)):  # per region: mean and SD over draws and pixels
        r, o = ref[:, :, half].double(), ours[:, :, half].double()
        assert abs(r.mean() - o.mean()) < 0.1 * r.std() + 1e-4
        assert abs(r.std() / o.std() - 1) < 0.05
