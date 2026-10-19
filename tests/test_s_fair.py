"""019 §10c: B6-fair S input. One corruption (= (a')'s draws), one field codec, the readings."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kstest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import shift_model_check as a_prime  # noqa: E402
from s_fair_eval import cluster_bootstrap, reading  # noqa: E402

from gyrorestore.benchmark import K  # noqa: E402
from gyrorestore.motion_field import decode, encode, generate  # noqa: E402
from gyrorestore.recipe import EQ3_MEAN, EQ3_STD, centre_shift, supplement_corruption  # noqa: E402

T = (np.arange(11) * 4_761_905).astype(np.int64)
W = np.tile([0.4, -0.3, 0.6], (11, 1)) + np.linspace(0, 0.2, 11)[:, None]


def test_corruption_statistics_match_the_supplement():
    rng = np.random.default_rng(0)
    draws = [supplement_corruption(11, rng) for _ in range(10_000)]
    noise = np.concatenate([n for n, _ in draws])
    se = np.array(EQ3_STD) / np.sqrt(len(noise))
    assert np.all(np.abs(noise.mean(0) - np.array(EQ3_MEAN)) <= 3 * se)
    assert np.all(np.abs(noise.std(0) / np.array(EQ3_STD) - 1) <= 0.02)
    shift = np.stack([d for _, d in draws])
    assert np.abs(shift).max() <= 500
    for axis in range(2):
        assert kstest(shift[:, axis], "uniform", args=(-500, 1000)).statistic <= 0.02


def test_noise_is_the_draw_a_prime_validated():
    for case in (14, 97, 2112):
        mine, _ = supplement_corruption(11, np.random.default_rng(case))
        theirs = np.random.default_rng(case).normal(a_prime.EQ3_MEAN, a_prime.EQ3_STD, (11, 3))
        assert np.array_equal(mine, theirs)


def test_centre_shift_round_trips_through_a_prime_fit():
    k = np.array(K, dtype=np.float64)
    clean = generate(T, W, k, (720, 1280)).point_homographies
    assert np.allclose(centre_shift(clean, [0, 0]), clean)
    d = np.array([-420.0, 275.0])
    assert np.abs(a_prime.fit_shift(centre_shift(clean, d), k) - d).max() < 5


def test_field_codec_reproduces_the_generator():
    field = generate(T, W, np.array(K), (720, 1280))
    assert np.array_equal(encode(field.point_homographies, (720, 1280)), field.vectors)
    p = np.array([[x, y, 1.0] for x in (0, 640, 1279) for y in (0, 360, 719)])
    a, b = (
        np.einsum("kij,nj->kni", h, p)
        for h in (field.point_homographies, decode(field.vectors).point_homographies)
    )
    assert np.abs(a[..., :2] / a[..., 2:] - b[..., :2] / b[..., 2:]).max() < 1e-4
    assert np.allclose(decode(field.vectors).point_homographies, a_prime.decode(field.vectors))


def test_readings_and_cluster_bootstrap():
    assert reading(1.2, [0.4, 2.0]) == "H is an S lever"
    assert reading(0.2, [0.1, 0.3]) == "not a lever"
    assert reading(0.6, [-0.1, 1.3]) == "not a lever"
    assert reading(0.6, [0.2, 1.0]) == "modest"
    delta = [1.0] * 10 + [0.0] * 10
    lo, hi = cluster_bootstrap(delta, [0] * 10 + [1] * 10, draws=2000)
    assert lo == 0.0 and hi == 1.0  # two clusters: resampling whole clusters


def test_no_reading_on_incomplete_or_unchecked_rows():
    from s_fair_eval import gate

    sanity = [1, 2]

    def row(i, clean=None):
        r = {"id": i, "stored_clean_psnr": 23.4725, "fair_psnr": 22.0}
        return r | ({"clean_psnr": clean} if clean is not None else {})

    three = [row(1, 23.47), row(2, 23.48), row(3)]
    assert gate(three, sanity, cases=150).startswith("INCOMPLETE")
    no_sanity = [row(i) for i in range(1, 151)]
    assert gate(no_sanity, sanity).startswith("INCOMPLETE")  # nan drift must not pass
    full = [row(1, 23.4725), row(2, 23.4725)] + [row(i) for i in range(3, 151)]
    assert gate(full, sanity) is None
    drifted = [row(1, 23.6), row(2, 23.6)] + [row(i) for i in range(3, 151)]
    assert gate(drifted, sanity).startswith("ABORT")


def test_fitshift_conversion_recovers_the_shifted_operator():
    from s_fair_eval import converted

    from gyrorestore.motion_field import resample

    k = np.array(K, dtype=np.float64)
    field = generate(T, W, k, (720, 1280))
    count = field.pose_count(2.0)
    # d = 0: fitshift equals the dense2px conversion
    h0, w0 = converted(field.vectors, "dense2px")
    h1, w1 = converted(field.vectors, "fitshift")
    assert h0.shape == h1.shape and np.allclose(w0, w1)
    p = np.array([[x, y, 1.0] for x in (0, 640, 1279) for y in (0, 360, 719)])

    def px(h):
        q = np.einsum("kij,nj->kni", np.linalg.inv(h.numpy()), p)
        return q[..., :2] / q[..., 2:]

    assert np.abs(px(h0) - px(h1)).max() < 0.05
    # round trip: a shifted field returns T_d resample(P_clean) T_-d
    d = np.array([350.0, -260.0])
    shifted = encode(centre_shift(field.point_homographies, d), (720, 1280))
    count = decode(shifted).pose_count(2.0)  # the conversion counts poses on the field it is given
    want = centre_shift(resample(field.point_homographies, count, k), d)
    got = np.linalg.inv(converted(shifted, "fitshift")[0].numpy())
    q = lambda hs: np.einsum("kij,nj->kni", hs, p)  # noqa: E731
    a, b = q(want), q(got)
    assert np.abs(a[..., :2] / a[..., 2:] - b[..., :2] / b[..., 2:]).max() < 0.1
    # §12 unshift: the same shifted field returns the CLEAN resample(P_clean), no re-shift
    want = resample(field.point_homographies, count, k)
    a, b = q(want), q(np.linalg.inv(converted(shifted, "unshift")[0].numpy()))
    assert np.abs(a[..., :2] / a[..., 2:] - b[..., :2] / b[..., 2:]).max() < 0.1


@pytest.mark.skipif(
    not (
        os.environ.get("R1_A7")
        and os.environ.get("R1_DRUNET")
        and (ROOT / "data/GyroBlur-Synth/train/sharp").exists()
    ),
    reason="needs A7, DRUNet, data",
)
def test_unshift_mode_reproduces_the_replication_rows(tmp_path):
    """§12: the named conversion reproduces two committed replication rows (MPS/CUDA tolerance)."""
    import subprocess

    import torch

    device = "cuda" if torch.cuda.is_available() else "mps"
    out = tmp_path / "rows.jsonl"
    cmd = [sys.executable, "examples/s_fair_eval.py", "run", "--device", device, "--fair-only",
           "--conversion", "unshift", "--finetuned", os.environ["R1_A7"], "--drunet",
           os.environ["R1_DRUNET"], "--out", str(out), "--ids", "417", "1271",
           "--root", str(ROOT / "data/GyroBlur-Synth")]  # fmt: skip
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)
    ref = {
        r["id"]: r["fair_psnr"]
        for r in map(
            json.loads,
            (ROOT / "reports/unshift-replication/unshift.jsonl").read_text().splitlines(),
        )
    }
    got = {r["id"]: r["fair_psnr"] for r in map(json.loads, out.read_text().splitlines())}
    assert got.keys() == {417, 1271}
    assert all(abs(got[i] - ref[i]) < 0.02 for i in got)


def test_light_y_is_input_derived_and_dilated():
    import torch
    from s_fair_eval import light_y

    y = torch.zeros(20, 20, 3)
    y[10, 10, 1] = 0.99
    m = light_y(y)
    assert m[10, 10] and m[7, 13] and not m[6, 10] and m.sum() == 49
