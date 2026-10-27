import math
import random
import statistics
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from gyrorestore import perturb
from gyrorestore.geometry import rotation_vector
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


def _p(seed=3):
    return perturb.sample(random.Random(seed), 1280, 720, clean=False, dr=True)


def test_dr_is_drawn_last_and_only_on_request():
    old, new = (
        perturb.sample(random.Random(5), 1280, 720),
        perturb.sample(random.Random(5), 1280, 720, dr=True),
    )
    assert old.dr == (0.0, 0.0, 0.0) and new == replace(old, dr=new.dr)  # pre-§31 fields bit-equal
    assert perturb.sample(random.Random(5), 1280, 720, clean=True, dr=True) == Perturbation()
    draws = [_p(s).dr for s in range(400)]
    flat = [v for d in draws for v in d]
    assert max(abs(v) for v in flat) <= math.radians(perturb.DR_CLIP_DEG) + 1e-12
    assert abs(math.degrees(statistics.pstdev(flat)) - perturb.DR_STD_DEG) < 0.05


def test_scale_dr_and_ois_log_linear_and_positive():
    p = replace(_p(), ois=0.3)
    assert perturb.scale(p, 1) is p and perturb.scale(p, 0) == Perturbation()
    half = perturb.scale(p, 0.5)
    assert half.dr == tuple(v * 0.5 for v in p.dr) and math.isclose(half.ois, 0.3**0.5)
    for s in range(300):
        q = perturb.sample(random.Random(s), 1280, 720, clean=False)
        assert all(perturb.scale(q, k).ois > 0 for k in (0, 0.5, 1.0, 1.25, 1.43, 1.5))


def test_corrected_by_true_labels_leaves_only_uncorrected_fields():
    p = _p()
    q = perturb.corrected(p, perturb.labels(p))
    assert q.t_d == 0 and q.bias == (0.0, 0.0, 0.0) and q.pivot == (0.0, 0.0)
    assert math.isclose(q.ois, 1.0) and max(abs(v) for v in q.dr) < 1e-12
    assert (q.focal, q.white, q.obj) == (p.focal, p.white, p.obj)
    same = perturb.corrected(p, perturb.no_correction())
    assert (
        replace(same, dr=p.dr) == p
        and max(abs(a - b) for a, b in zip(same.dr, p.dr, strict=True)) < 1e-15
    )


def test_model_inputs_put_dr_in_the_extrinsics():
    p = Perturbation(dr=(0.01, -0.02, 0.003))
    _, _, nuisance = perturb.model_inputs(torch.zeros(5, 3, dtype=torch.float64), torch.eye(3), p)
    assert nuisance[4:7].tolist() == [0.01, -0.02, 0.003]


def _cam_rates(rates, phi, align):
    """exposure_homographies' camera-frame rates: R(φ[4:]) A (gyro − φ[1:4])."""
    return (rates - phi[1:4]) @ (rotation_vector(phi[4:]) @ align).T


def test_geometry_correction_zero_is_exact_and_inverts_the_s_path_model():
    g = torch.randn(50, 3, dtype=torch.float64)
    k = torch.tensor([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]], dtype=torch.float64)
    align = torch.tensor([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=torch.float64)
    base = torch.tensor([0.005, 0.001, -0.002, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    r, k2, phi = perturb.geometry_correction(g, k, align, perturb.no_correction(), base)
    assert torch.equal(r, g) and torch.equal(k2, k) and torch.equal(phi, base)
    # an S-path model error (camera frame R(dr)(A g + b), t_d late, pivot shifted; ois = 1) written
    # as geometry inputs, corrected by its own labels, gives the error-free rates and K back
    e = replace(_p(7), ois=1.0)
    b, dr = torch.tensor(e.bias, dtype=torch.float64), torch.tensor(e.dr, dtype=torch.float64)
    phi_err = torch.zeros(7, dtype=torch.float64)
    phi_err[0], phi_err[1:4], phi_err[4:7] = e.t_d, -align.T @ b, dr
    k_err = k.clone()
    k_err[0, 2] += e.pivot[0]
    k_err[1, 2] += e.pivot[1]
    want = (g @ align.T + b) @ rotation_vector(dr).T
    torch.testing.assert_close(_cam_rates(g, phi_err, align), want)
    r, k2, phi = perturb.geometry_correction(g, k_err, align, perturb.labels(e), phi_err)
    torch.testing.assert_close(_cam_rates(r, phi, align), g @ align.T)
    torch.testing.assert_close(k2, k)
    assert abs(float(phi[0])) < 1e-15
    # a partial correction matches corrected()'s S-path model R(dr')(x + b − b̂) / ois'
    corr = {
        "t_d": 0.0,
        "bias": (0.004, -0.01, 0.002),
        "log_ois": math.log(1.3),
        "pivot": (0.0, 0.0),
        "dr": (0.002, 0.0, -0.004),
    }
    q = perturb.corrected(e, corr)
    s_model = (
        (g @ align.T + torch.tensor(q.bias, dtype=torch.float64))
        @ rotation_vector(torch.tensor(q.dr, dtype=torch.float64)).T
        / q.ois
    )
    r, _, phi = perturb.geometry_correction(g, k_err, align, corr, phi_err)
    torch.testing.assert_close(_cam_rates(r, phi, align), s_model)
    # OIS alone: a model at g / ois is restored by its log gain
    r, _, phi = perturb.geometry_correction(
        g / 0.6, k, align, perturb.no_correction() | {"log_ois": math.log(0.6)}
    )
    torch.testing.assert_close(_cam_rates(r, phi, align), g @ align.T)


V1CAL = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/v1cal/x/GyroVD_Syn_train")


@pytest.mark.skipif(not V1CAL.exists(), reason="needs the V1 calibration frames (SSD)")
def test_v1_zero_recipe_correction_is_the_frame_operator():
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
    import gate_g

    pick = json.loads(Path("reports/v1-a2-calibration.json").read_text())["frames"][
        0
    ]  # cal frame 1
    frame = gate_g.Frame(V1CAL / pick["video"], pick["index"], torch.device("cpu"))
    nuisance = torch.zeros(7, dtype=torch.float64)
    nuisance[0] = 0.005
    want = frame.operator(nuisance, None)
    got = frame.corrected_operator(perturb.no_correction(), nuisance)
    assert torch.equal(got.homographies, want.homographies) and torch.equal(
        got.weights, want.weights
    )
