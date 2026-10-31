import json
import random
import sys
from dataclasses import replace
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


def test_scale_identity_clean_and_linear():  # OIS: log-linear
    p = _draw()
    assert perturb.scale(p, 1) is p
    assert perturb.scale(p, 0) == perturb.Perturbation()
    half = perturb.scale(p, 0.5)
    assert half.t_d == p.t_d * 0.5 and half.white == 0.5 and half.focal == 1 + (p.focal - 1) / 2
    assert half.ois == p.ois**0.5  # log-linear OIS gain (linear went <= 0 for k > 1.43)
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


def test_draw_keeps_pre_dr_fields_and_crop():
    for case in (17, 852):
        k, p, crop = tab.draw_of(case, 0)
        rng = random.Random(f"s30-tab-{case}-0")
        k0 = rng.uniform(0, tab.K_MAX)
        old = perturb.sample(rng, tab.SHAPE[1], tab.SHAPE[0], clean=False)
        old_crop = np.random.default_rng(rng.getrandbits(63))
        assert k == k0 and replace(p, dr=(0.0, 0.0, 0.0)) == perturb.scale(old, k)
        assert any(p.dr) and crop.integers(1 << 30) == old_crop.integers(1 << 30)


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
    op = r27.operator_v1(case, p, starts, st, 0, torch.device("cpu"))  # the v1 field path
    h, w = converted(fair_field(case, *window(case, starts, st))[0], "unshift")
    assert torch.equal(op.homographies, h.float()) and torch.equal(op.weights, w.float())
    noisy, ref = r27.observed(case, p, mats)
    want, want_ref, *_ = u018_pilot.dev_case(r27.ROOT, case, starts, st, mats)
    assert torch.equal(noisy, want) and np.array_equal(ref, want_ref)


def _reference_table(y, op, support, sharp, dru, sigma_n, s0=None):
    """The pre-batching table: node() one at a time."""
    target = torch.from_numpy(sharp).permute(2, 0, 1).float().div(255)
    l1 = torch.zeros(len(tab.GRID_SIGMA), len(tab.GRID_C))
    psnr = torch.zeros_like(l1)
    for i, s in enumerate(tab.GRID_SIGMA):
        for j, c in enumerate(tab.GRID_C):
            x = tab.node(y, op, support, dru, sigma_n, s, c, s0)
            l1[i, j] = float(torch.nn.functional.l1_loss(x, target))
            psnr[i, j] = tab.gyroblur_metrics(x, sharp)["psnr_db"]
    return l1, psnr


@pytest.mark.parametrize("crop", [False, True])
def test_shared_solve_table_matches_node_by_node(crop):
    y, op, support, dru = _toy(2)
    sharp = (torch.rand(64, 64, 3, generator=torch.Generator().manual_seed(5)) * 255).numpy()
    sharp = sharp.astype(np.uint8)
    sigma_n = _sigma_n(y, support)
    s0 = r27.e1_solve(y, op, support, dru)[2] if crop else None
    want_l1, want_psnr = _reference_table(y, op, support, sharp, dru, sigma_n, s0)
    l1, psnr = tab.table(y, op, support, sharp, dru, sigma_n, s0)
    np.testing.assert_allclose(l1, want_l1, rtol=1e-4)
    assert (psnr - want_psnr).abs().max() < 1e-3  # dB


def test_shifted_solves_match_cg_per_shift():
    y, op, support, _ = _toy(4)
    mask = torch.from_numpy(support)[None].expand(3, -1, -1).float()
    shifts, scales = [1e-3, 0.02, 0.5, 4.0], [0.1, 1.0, 0.35, 1.0]
    got = tab.shifted_solves(y, op, mask, shifts, scales)
    for mu, x in zip(shifts, got, strict=True):
        b = op.adjoint(y * mask) + mu * y
        want = tab.conjugate_gradient(lambda v, mu=mu: op.adjoint(op.forward(v) * mask) + mu * v,
                                      b, initial=y, steps=300, rtol=1e-5).image  # fmt: skip
        assert (x - want).abs().max() < 1e-4


def test_quant_check_finds_at_least_the_grid_optimum():
    y, op, support, dru = _toy(6)
    sharp = (torch.rand(64, 64, 3, generator=torch.Generator().manual_seed(7)) * 255).numpy()
    sharp = sharp.astype(np.uint8)
    sigma_n = _sigma_n(y, support)
    s0 = r27.e1_solve(y, op, support, dru)[2]
    _, psnr = tab.table(y, op, support, sharp, dru, sigma_n, s0)
    q = tab.quant(y, op, support, sharp, dru, sigma_n, s0, psnr)
    assert q["grid_psnr"] == float(psnr.max()) and q["wide_psnr"].shape == (25, 15)
    assert q["gap_db"] > -0.05  # the wide grid brackets the 35 nodes
    s, c = q["continuous_at"]
    assert tab.WIDE_SIGMA[0] <= s <= tab.WIDE_SIGMA[-1] and tab.WIDE_C[0] <= c <= 1


def test_resample_is_linear_over_the_window():
    t = np.array([0.0, 1.0, 3.0])
    rates = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 2.0], [3.0, 1.0, 2.0]])
    g = tab.resample(t, rates)
    assert g.shape == (3, tab.GYRO_STEPS) and g.dtype == np.float32
    np.testing.assert_allclose(g[0], np.linspace(0, 3, tab.GYRO_STEPS), atol=1e-6)  # rate = t
    assert np.all(g[1] == 1) and np.all(g[2] == 2)


def _needs_s():
    return pytest.mark.skipif(not (r27.ROOT / "train").exists(), reason="needs S train (SSD)")


@_needs_s()
def test_crop_case_reproduces_make_sample(monkeypatch):
    from s_fair_eval import stream

    monkeypatch.setattr(tab, "table", lambda *a, **k: (torch.zeros(9, 7), torch.zeros(9, 7)))
    dev = torch.device("cpu")
    dru = DRUNet(channels=3, widths=(4, 8, 8, 8), blocks=2).eval()  # inputs need only the e1 path
    starts, st = stream(r27.ROOT)
    mats = rsblur.matrices()
    case = tab.table_ids("train")[1]
    rec = tab.make_sample(case, 0, dru, starts, st, mats, dev)
    yc, cop, cs, sc, sigma_n, s0, p = tab.crop_case(case, 0, dru, starts, st, mats, dev)
    top, left = rec["box"][:2]
    assert sigma_n == rec["sigma_n"] and tuple(yc.shape[-2:]) == (tab.CROP, tab.CROP)
    window = (slice(top, top + tab.CROP), slice(left, left + tab.CROP))
    assert np.array_equal(sc, tab.r27.observed(case, p, mats)[1][window])
    again = tab.crop_case(case, 0, dru, starts, st, mats, dev, box=rec["box"])
    assert torch.equal(again[0], yc) and torch.equal(again[1].homographies, cop.homographies)
    assert rec["gyro"].shape == (3, tab.GYRO_STEPS) and "table_l1" in rec


V1ROOT = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/v1cal/x")


@pytest.mark.skipif(not V1ROOT.exists(), reason="needs the V1 calibration frames (SSD)")
def test_v1_restore_at_49_1_is_the_v1_t1_e1_arm():
    import gate_g
    import s30_v1_inputs as v1
    from r_gyroblur_real import FLOOR
    from r_t1 import s2_terms

    from gyrorestore.benchmark import gyrodvd_metrics
    from gyrorestore.drunet import gamma_denoise
    from gyrorestore.pnp import restore_pnp

    torch.manual_seed(0)
    dru = DRUNet(channels=3, widths=(4, 8, 8, 8), blocks=2).eval()
    pick = v1.picks()[0]
    case = v1.v1_case(pick, V1ROOT, dru, torch.device("cpu"))
    frame, op = case.frame, case.op
    sigma = max(tab.blind_sigma(frame.y_np, case.support), FLOOR)  # v1_t1's e1 arm, line for line
    mask = torch.from_numpy(case.support)[None].expand(3, -1, -1)
    terms = s2_terms("e1", frame.y, op)

    def den(z, s):
        return gamma_denoise(dru, z, s, sigma_map=False)

    with torch.no_grad():
        x = restore_pnp(frame.y, op.forward, op.adjoint, den, noise_sigma=sigma, mask=mask, **terms)
    reference = gate_g.stored_reference(case.folder, pick["index"])
    want = gyrodvd_metrics(gate_g.srgb_bytes(x.image), reference)["psnr_db"]
    assert v1.restore(case, dru, 49, 1.0) == want
    assert v1.gyro_v1(frame).shape == (3, tab.GYRO_STEPS)
    assert pick in json.loads(v1.PICKS.read_text())["frames"][8:20]
