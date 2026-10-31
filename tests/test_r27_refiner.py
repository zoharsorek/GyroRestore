import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import r27_refiner as r27  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402


def test_step0_output_is_xhat_bit_exact():
    feats = torch.rand(2, 23, 64, 96) * 1.4 - 0.2  # x̂ may leave [0, 1]
    with torch.no_grad():
        out = r27.Model()(feats)
    assert torch.equal(out, feats[:, :3])


def test_object_keeps_the_surrounding_noise_level():
    h, w = 256, 384
    yy, xx = np.mgrid[0:h, 0:w] / 64.0
    smooth = 0.35 + 0.15 * np.sin(xx) * np.cos(yy)  # low-frequency content: HF = noise
    clean = torch.from_numpy(np.repeat(smooth[..., None], 3, -1).astype(np.float32))
    sat = torch.zeros_like(clean)
    obj = {"centre": (192.0, 128.0), "radii": (60.0, 50.0), "angle": 0.3, "direction": 1.0}
    p = perturb.Perturbation(t_d=0.001, white=True, obj=obj | {"length": 40.0})
    noisy = r27.world(clean, sat, p, 7, rsblur.matrices()).numpy().mean(-1)
    hf = ndimage.laplace(noisy)
    m = perturb.object_mask(p, h, w).numpy()
    inside, outside = hf[m > 0.95].std(), hf[m < 0.05].std()
    assert abs(inside / outside - 1) < 0.10


def test_pivot_focal_identity_and_conjugation():
    h = torch.eye(3, dtype=torch.float64).repeat(4, 1, 1)
    h[:, 0, 2] = torch.arange(4.0)
    torch.testing.assert_close(r27.pivot_focal(h, perturb.Perturbation()), h)
    moved = r27.pivot_focal(h, perturb.Perturbation(pivot=(30.0, -10.0), focal=1.02))
    assert not torch.allclose(moved, h)


def test_shifted_rates_zero_is_exact_and_shift_interpolates():
    t = np.arange(40, dtype=np.int64) * 5_000_000  # 200 Hz
    rates = np.stack([np.arange(40.0), -np.arange(40.0), np.zeros(40)], 1)
    t_ns, r = r27.shifted_rates((t, rates), 10, 0.0)
    assert np.array_equal(r, rates[10:21])
    _, r = r27.shifted_rates((t, rates), 10, 0.0025)  # half a sample later
    np.testing.assert_allclose(r[:, 0], rates[10:21, 0] + 0.5)


@pytest.mark.skipif(not (r27.ROOT / "train").exists(), reason="needs the S train data (SSD)")
def test_clean_draw_is_the_s_fair_path_and_ids_are_committed():
    import u018_pilot
    from s_fair_eval import converted, fair_field, stream, window

    ids = r27.committed_ids("train")
    assert len(ids) == 600 and len(r27.committed_ids("held")) == 60
    case = ids[0]
    starts, st = stream(r27.ROOT)
    mats = rsblur.matrices()
    clean = perturb.Perturbation()
    op = r27.operator_v1(case, clean, starts, st, 0, torch.device("cpu"))  # the v1 field path
    h, w = converted(fair_field(case, *window(case, starts, st))[0], "unshift")
    assert torch.equal(op.homographies, h.float()) or torch.allclose(
        op.homographies.double(), h, atol=1e-5
    )
    torch.testing.assert_close(op.weights.double().cpu(), w, atol=1e-6, rtol=0)
    noisy, ref = r27.observed(case, clean, mats)
    want, want_ref, *_ = u018_pilot.dev_case(r27.ROOT, case, starts, st, mats)
    assert torch.equal(noisy, want) and np.array_equal(ref, want_ref)


def _e1_rows(n=2, h=48, w=64):
    g = torch.Generator().manual_seed(1)
    return [
        {
            "s1": (torch.rand(3, h, w, generator=g) * 1.3 - 0.1).half(),
            "z1": torch.rand(3, h, w, generator=g).half(),
            "r1": (torch.randn(3, h, w, generator=g) * 0.01).half(),
            "light": torch.rand(h, w, generator=g) > 0.9,
            "valid": torch.rand(h, w, generator=g) > 0.1,
            "sharp": (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8),
            "sigma_u": 0.05 + 0.01 * i,
            "clean": i == 0,
            "base_psnr": 20.0,
        }
        for i in range(n)
    ]


def test_e1_refiner_channels_and_step0_is_z1_bit_exact():
    rows = _e1_rows()
    b = r27.batch_e1(rows, [0, 1], [(0, 0, 0)] * 2, torch.device("cpu"))
    assert r27.ARCH1["channels"] == 3 + 3 + 3 + 1 + 1  # s1^γ, z1^γ, r1, light_y, valid
    with torch.no_grad():
        assert torch.equal(r27.Refiner1()(b), b["z1"])


def test_denoise_e1_matches_gamma_denoise_bit_exact():
    from gyrorestore.drunet import DRUNet, gamma_denoise

    torch.manual_seed(0)
    dru = DRUNet(channels=3, widths=(4, 8, 8, 8), blocks=2).eval()
    s1 = torch.rand(3, 40, 52) * 1.2 - 0.1  # not a multiple of 8: the pad path
    sigma = 49 / 255
    with torch.no_grad():
        want = gamma_denoise(dru, s1, sigma, sigma_map=False)
        got = r27.denoise_e1(dru, s1[None], [r27.scalar_sigma_u(s1, sigma)])[0]
    assert torch.equal(got, want)


def test_e1_adapter_step0_is_plain_denoiser_bit_exact():
    pytest.importorskip("gyrorestore.adapter")
    from gyrorestore.adapter import AdaptedDRUNet
    from gyrorestore.drunet import DRUNet

    torch.manual_seed(0)
    dru = DRUNet(channels=3, widths=(4, 8, 8, 8), blocks=2).eval()
    rows = _e1_rows()
    b = r27.batch_e1(rows, [0, 1], [(8, 8, 32)] * 2, torch.device("cpu"))
    model = r27.Adapter1.__new__(r27.Adapter1)
    torch.nn.Module.__init__(model)
    model.net = AdaptedDRUNet(dru, rank=r27.RANK)
    with torch.no_grad():
        got = model(b)
        want = r27.denoise_e1(dru, b["s1"], b["sigma_u"])
    assert torch.equal(got, want)


def test_overfit_gap_definition():
    steps = [200, 400, 600, 800, 1000]
    # held minimum at 400 (< 50%), train falls 1.0 → 0.7 after it: gap
    assert r27.overfit_gap(steps, [1.2, 1.0, 0.9, 0.8, 0.7], [0.5, 0.4, 0.45, 0.5, 0.55], 1000)
    # train falls only 10% after the minimum: no gap
    assert not r27.overfit_gap(steps, [1.2, 1.0, 0.95, 0.92, 0.9], [0.5, 0.4, 0.45, 0.5, 0.5], 1000)
    # held keeps improving (minimum at the end): no gap
    assert not r27.overfit_gap(steps, [1.2, 1.0, 0.8, 0.6, 0.5], [0.5, 0.45, 0.4, 0.35, 0.3], 1000)


def test_e1_crops_draw_like_the_8stage_crops():
    rows = _e1_rows(3, 300, 320)
    for r in rows:
        r["features"] = torch.zeros(1, 300, 320)
    a, b = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    r27.crops(rows, a, torch.device("cpu"))
    r27.crops_e1(rows, b, torch.device("cpu"))
    assert torch.equal(a.get_state(), b.get_state())


def test_model_rates_dr_rotates_camera_rates_and_zero_is_exact():
    rates = np.random.default_rng(0).standard_normal((11, 3))
    p = perturb.Perturbation(bias=(0.01, 0.0, -0.02), ois=0.8)
    assert np.array_equal(r27.model_rates(rates, p, 3, 0), (rates + np.asarray(p.bias)) / 0.8)
    q = perturb.Perturbation(bias=p.bias, ois=0.8, dr=(0.01, -0.02, 0.005))
    from scipy.spatial.transform import Rotation

    want = (rates + np.asarray(p.bias)) @ Rotation.from_rotvec(q.dr).as_matrix().T / 0.8
    np.testing.assert_allclose(r27.model_rates(rates, q, 3, 0), want, rtol=1e-12)


@pytest.mark.skipif(not (r27.ROOT / "train").exists(), reason="needs the S train data (SSD)")
def test_true_correction_gives_the_operator_without_those_errors():
    import random

    from s_fair_eval import stream

    case = r27.committed_ids("train")[0]
    starts, st = stream(r27.ROOT)
    p = perturb.sample(random.Random(11), r27.SHAPE[1], r27.SHAPE[0], clean=False, dr=True)
    q = perturb.corrected(p, perturb.labels(p))
    bare = perturb.Perturbation(white=p.white, focal=p.focal, obj=p.obj)
    got = r27.operator(case, q, starts, st, 0, torch.device("cpu"))
    want = r27.operator(case, bare, starts, st, 0, torch.device("cpu"))
    torch.testing.assert_close(got.homographies, want.homographies, rtol=1e-5, atol=1e-5)
    zero = perturb.corrected(p, perturb.no_correction())
    cpu = torch.device("cpu")
    torch.testing.assert_close(r27.operator(case, zero, starts, st, 0, cpu).homographies,
                               r27.operator(case, p, starts, st, 0, cpu).homographies)  # fmt: skip
