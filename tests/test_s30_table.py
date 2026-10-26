import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import gamma_wrap  # noqa: E402
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402
from gyrorestore.drunet import DRUNet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402


def _draw():
    return perturb.sample(random.Random(3), 1280, 720, clean=False)


def test_scale_identity_clean_and_linear():
    p = _draw()
    assert perturb.scale(p, 1) is p
    assert perturb.scale(p, 0) == perturb.Perturbation()
    half = perturb.scale(p, 0.5)
    assert half.t_d == p.t_d * 0.5 and half.white == 0.5 and half.focal == 1 + (p.focal - 1) / 2
    obj = perturb.Perturbation(obj={"length": 40.0, "centre": (0.0, 0.0)})
    assert perturb.scale(obj, 0.5).obj["length"] == 20.0 and perturb.scale(obj, 0).obj == {}


def test_white_noise_unchanged_at_k1_and_scaled_at_k():
    p, rates = _draw(), np.ones((11, 3))
    rng = np.random.default_rng(10 * 7 + 0)
    noise = rng.standard_normal(rates.shape) * np.asarray(perturb.WHITE_STD)
    old = (rates + np.asarray(p.bias) + np.asarray(perturb.WHITE_MEAN) + noise) / p.ois
    assert np.array_equal(r27.model_rates(rates, p, 7, 0), old)  # pre-scale formula, bit for bit
    q = perturb.scale(p, 0.5)
    want = (rates + np.asarray(q.bias) + (np.asarray(perturb.WHITE_MEAN) + noise) * 0.5) / q.ois
    np.testing.assert_allclose(r27.model_rates(rates, q, 7, 0), want, rtol=1e-12)


def test_draw_is_deterministic_and_in_range():
    a, b = tab.draw_of(17, 0), tab.draw_of(17, 0)
    assert a[0] == b[0] and a[1] == b[1] and a[2].integers(1 << 30) == b[2].integers(1 << 30)
    assert 0 <= a[0] <= tab.K_MAX and tab.draw_of(17, 1)[0] != a[0]
    assert (49, 1.0) in [(s, c) for s in tab.GRID_SIGMA for c in tab.GRID_C]


def _toy(seed=0, h=64, w=64):
    g = torch.Generator().manual_seed(seed)
    hom = torch.eye(3).repeat(5, 1, 1)
    hom[:, 0, 2] = torch.linspace(-3, 3, 5)
    op = MotionBlur(hom, torch.full((5,), 0.2), (h, w))
    x = torch.rand(3, h, w, generator=g)
    y = (op.forward(x) + 0.02 * torch.randn(3, h, w, generator=g)).clamp(0, 1)
    support = op.mask.numpy() & (torch.rand(h, w, generator=g) > 0.05).numpy()
    torch.manual_seed(seed)
    return y, op, support, DRUNet(channels=3, widths=(4, 8, 8, 8), blocks=2).eval()


def _sigma_n(y, support):
    return max(tab.blind_sigma(y.permute(1, 2, 0).numpy(), support), tab.FLOOR)


def test_full_node_at_e1_is_dpir_bit_for_bit():
    y, op, support, dru = _toy()
    want, _ = gamma_wrap.dpir(y, op, support, dru, False, **r27.E1)
    got = tab.node(y, op, support, dru, _sigma_n(y, support), 49, 1.0)
    assert torch.equal(got, want)


def test_crop_node_with_its_own_s0_is_dpir_bit_for_bit():
    y, op, support, dru = _toy(1)
    want, _, s1, _ = r27.e1_solve(y, op, support, dru)
    got = tab.node(y, op, support, dru, _sigma_n(y, support), 49, 1.0, s0=s1)
    assert torch.equal(got, want)


@pytest.mark.skipif(not (r27.ROOT / "train").exists(), reason="needs the S train data (SSD)")
def test_k0_is_the_s50_fair_path():
    import u018_pilot
    from s_fair_eval import converted, fair_field, stream, window

    case = tab.table_ids("train")[0]
    starts, st = stream(r27.ROOT)
    mats = rsblur.matrices()
    p = perturb.scale(tab.draw_of(case, 0)[1], 0)
    assert p == perturb.Perturbation()
    op = r27.operator(case, p, starts, st, 0, torch.device("cpu"))
    h, w = converted(fair_field(case, *window(case, starts, st))[0], "unshift")
    assert torch.equal(op.homographies, h.float()) and torch.equal(op.weights, w.float())
    noisy, ref = r27.observed(case, p, mats)
    want, want_ref, *_ = u018_pilot.dev_case(r27.ROOT, case, starts, st, mats)
    assert torch.equal(noisy, want) and np.array_equal(ref, want_ref)
