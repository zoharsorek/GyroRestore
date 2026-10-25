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
    feats = torch.rand(2, 14, 64, 96) * 1.4 - 0.2  # x̂ may leave [0, 1]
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
    op = r27.operator(case, clean, starts, st, 0, torch.device("cpu"))
    h, w = converted(fair_field(case, *window(case, starts, st))[0], "unshift")
    assert torch.equal(op.homographies, h.float()) or torch.allclose(
        op.homographies.double(), h, atol=1e-5
    )
    torch.testing.assert_close(op.weights.double().cpu(), w, atol=1e-6, rtol=0)
    noisy, ref = r27.observed(case, clean, mats)
    want, want_ref, *_ = u018_pilot.dev_case(r27.ROOT, case, starts, st, mats)
    assert torch.equal(noisy, want) and np.array_equal(ref, want_ref)
