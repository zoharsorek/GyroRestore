import random
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples"))

from gyrorestore import hprime, perturb  # noqa: E402
from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.recipe import so3_exp  # noqa: E402
from gyrorestore.recipe_head import FIELDS, labels  # noqa: E402

DATA = REPO / "data/GyroBlur-Synth"
needs_s = pytest.mark.skipif(not (DATA / "gyro_train.txt").exists(), reason="S gyro stream absent")


def _grid(n=384, k=9):
    ys, xs = torch.meshgrid(*[torch.linspace(0, n - 1, k, dtype=torch.float64)] * 2, indexing="ij")
    return torch.stack([xs.ravel(), ys.ravel(), torch.ones(k * k, dtype=torch.float64)])


def _coords(h, pts):
    q = h @ pts
    return q[:, :2] / q[:, 2:]


@pytest.fixture(scope="module")
def stream():
    from s_fair_eval import stream as read

    return read(DATA)


def test_so3_log_round_trip_and_gradient_at_zero():
    g = torch.Generator().manual_seed(0)
    for norm in (1e-9, 1e-5, 1e-2, torch.pi / 2):
        v = torch.randn(5, 3, generator=g, dtype=torch.float64)
        v = v / v.norm(dim=1, keepdim=True) * norm
        back = hprime.so3_log(so3_exp(v))
        assert (back - v).abs().max() <= 1e-12 + 1e-9 * norm, norm
        ref = Rotation.from_matrix(so3_exp(v).numpy()).as_rotvec()
        np.testing.assert_allclose(back.numpy(), ref, rtol=1e-9, atol=1e-15)
    v = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    jac = torch.autograd.functional.jacobian(lambda x: hprime.so3_log(so3_exp(x)), v)
    assert jac.isfinite().all() and torch.allclose(jac, torch.eye(3, dtype=torch.float64))


def _numpy_crop(case, draw, q, p, starts, st, box=None):
    """s30's crop operator on the numpy path for the (corrected) perturbation q; the box is the
    seeded s30 crop of p's own H when not given."""
    import r27_refiner as r27
    import s30_table as tab

    op = r27.operator(case, q, starts, st, draw, "cpu")
    if box is None:
        got = tab.crop_of(
            r27.operator(case, p, starts, st, draw, "cpu"), tab.draw_of(case, draw)[2]
        )
        box = got[:2]
    cop = tab.crop_op(op, *box)
    return cop.homographies.double(), cop.weights.double(), box


@needs_s
@pytest.mark.parametrize("exact_shift", [True, False])
def test_reproduces_the_numpy_crop_operator(stream, monkeypatch, exact_shift):
    """exact_shift: converted("unshift")'s fit_shift returns fair_field's true centre shift d, so
    only the port is compared (< 1e-3 px; 1.2e-4 on 29 Oct, the float32 cast). False: the real path,
    whose fit_shift misses d by ~0.2 px when the corrected motion is small (2.3e-3 px), < 5e-3."""
    import s30_table as tab
    import shift_model_check

    from gyrorestore.recipe import supplement_corruption

    starts, st = stream
    pts, worst, tol = _grid(), 0.0, 1e-3 if exact_shift else 5e-3
    for case in random.Random(0).sample(range(1, len(starts) + 1), 10):
        if exact_shift:
            rng = np.random.default_rng(case + hprime.FAIR_SEED_OFFSET)
            d = supplement_corruption(11, rng)[1]
            monkeypatch.setattr(shift_model_check, "fit_shift", lambda *_, d=d: d)
        for draw in (0, 1):
            _, p, _ = tab.draw_of(case, draw)
            cases = [(p, None, None), (p, perturb.labels(p), labels(asdict(p)))]
            cases.append((replace(p, t_d=0.0, dr=(0.0, 0.0, 0.0)), None, None))
            box = None
            for pp, corr, pred in cases:
                q = pp if corr is None else perturb.corrected(pp, corr)
                h_ref, w_ref, box = _numpy_crop(case, draw, q, p, starts, st, box)
                g = hprime.geometry(case, draw, pp, box, len(w_ref), starts, st, K)
                h, w = hprime.poses(g, pred)
                err = (_coords(h, pts) - _coords(h_ref, pts)).abs().max().item()
                worst = max(worst, err)
                assert err < tol, (case, draw, err)
                assert torch.allclose(w, w_ref, atol=1e-7)
    print(f"exact_shift={exact_shift}: max |torch − numpy| px {worst:.2e}")


@needs_s
def test_finite_differences_per_recipe_field(stream):
    import s30_table as tab

    starts, st = stream
    case, draw = 1234, 0
    _, p, _ = tab.draw_of(case, draw)
    g = hprime.geometry(case, draw, p, (100, 300), 41, starts, st, K)
    gen = torch.Generator().manual_seed(1)
    base = 0.5 * torch.randn(10, generator=gen, dtype=torch.float64)
    pts = _grid()
    weight = torch.randn(41, 2, 81, generator=gen, dtype=torch.float64)

    def scalar(pred):
        return (_coords(hprime.poses(g, pred)[0], pts) * weight).sum()

    step = 1e-3  # normalised units = 1e-3 SD of each field
    shift = lambda v: g.frame + g.t_d - v * hprime.SD[0]  # noqa: E731  # t_d query times
    for v in (base[0] - step, base[0] + step):  # no gyro sample between the ± queries
        assert torch.equal(
            torch.searchsorted(g.times, shift(v)), torch.searchsorted(g.times, shift(base[0]))
        )
    x = base.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(scalar(x), x)
    errors = {}
    for i, name in enumerate(FIELDS):
        e = torch.zeros(10, dtype=torch.float64)
        e[i] = step
        fd = (scalar(base + e) - scalar(base - e)) / (2 * step)
        errors[name] = abs(fd - grad[i]).item() / abs(grad[i]).item()
    print("relative FD error", {k: f"{v:.1e}" for k, v in errors.items()})
    assert max(errors.values()) <= 1e-4, errors


@needs_s
def test_truth_enters_only_as_the_observed_miscalibration(stream):
    """Auditor (label leakage): (i) Geometry holds no encoding shift d, sharp frame or true H′;
    (ii) the true Perturbation and the prediction enter only through their residual: shifting
    both by the same δ (t_d, bias, pivot, log OIS) or left-multiplying both rotations by the same
    Q (dr) leaves poses() unchanged, as on the gate path (the miscalibration of the observed
    inputs, corrected by the prediction). (iii) is test_reproduces_the_numpy_crop_operator."""
    from dataclasses import fields

    import s30_table as tab

    names = {f.name for f in fields(hprime.Geometry)}
    assert names == {"times", "rates", "frame", "white", "noise", "t_d", "bias", "ois", "pivot",
                     "focal", "dr", "k", "box", "count"}  # fmt: skip
    starts, st = stream
    case = 1234
    _, p, _ = tab.draw_of(case, 0)
    g = hprime.geometry(case, 0, p, (100, 300), 41, starts, st, K)
    gen = torch.Generator().manual_seed(3)
    g = replace(g, dr=0.004 * torch.randn(3, generator=gen, dtype=torch.float64))
    sd = torch.tensor(hprime.SD, dtype=torch.float64)
    pred = 0.5 * torch.randn(10, generator=gen, dtype=torch.float64)
    base = hprime.poses(g, pred)[0]
    delta = 0.3 * torch.randn(10, generator=gen, dtype=torch.float64)
    delta[7:] = 0
    shifted = replace(
        g,
        t_d=g.t_d + delta[0] * sd[0],
        bias=g.bias + delta[1:4] * sd[1:4],
        ois=g.ois * torch.exp(delta[4] * sd[4]),
        pivot=g.pivot + delta[5:7] * sd[5:7],
    )
    assert (hprime.poses(shifted, pred + delta)[0] - base).abs().max() <= 1e-12
    q = so3_exp(0.2 * torch.randn(3, generator=gen, dtype=torch.float64))
    rotated = replace(g, dr=hprime.so3_log(q @ so3_exp(g.dr)))
    turned = pred.clone()
    turned[7:] = hprime.so3_log(q @ so3_exp(pred[7:] * sd[7:])) / sd[7:]
    assert (hprime.poses(rotated, turned)[0] - base).abs().max() <= 1e-12
    assert (hprime.poses(shifted, pred)[0] - base).abs().max() > 1e-6  # the truth does matter
