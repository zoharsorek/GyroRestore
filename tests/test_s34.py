"""019 §34 step 1 (auditor C1, C2): the corrected GyroDeblurNet fields."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from test_kernel_set import geometry  # noqa: E402

from gyrorestore import kernel_set  # noqa: E402


def test_a_zero_correction_is_the_b6_fair_field():
    g = geometry()
    old = kernel_set.fair_field(g, 7, 0, 0, (64, 96))
    assert torch.equal(kernel_set.fair_field(g, 7, 0, 0, (64, 96), torch.zeros(10)), old)


def test_the_real_correction_inverts_a_known_corruption(tmp_path: Path, monkeypatch):
    """C2: a gyro.txt stream corrupted as the generator does (read t_d late, rotated by dr,
    divided by the OIS gain, biased, in the camera frame c = A·raw) comes back to the truth."""
    import s34_real
    from r_factorial import AXES

    from gyrorestore.recipe import so3_exp

    a = np.asarray(AXES, np.float64)
    corr = {"t_d": 3e-3, "bias": (2e-3, -1e-3, 4e-3), "log_ois": 0.2, "dr": (0.01, -0.02, 0.005),
            "pivot": (0.0, 0.0)}  # fmt: skip
    c0, c1 = np.array([0.3, -0.1, 0.2]), np.array([1.5, 0.7, -2.0])
    truth = lambda t: c0 + np.outer(t, c1)  # noqa: E731  # camera-frame rates, linear in t (s)
    rot = so3_exp(torch.tensor(corr["dr"], dtype=torch.float64)).numpy()
    s = np.arange(-50, 150) * 1e-3  # the recorded stream's timestamps (s)
    c_rec = (truth(s + corr["t_d"]) @ rot.T) / np.exp(corr["log_ois"]) + np.asarray(corr["bias"])
    raw = c_rec @ a  # c = A·raw, A a signed permutation
    scene = tmp_path / "001"
    scene.mkdir()
    lines = [f"{round(t * 1e9)} {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n"
             for t, v in zip(s, raw, strict=True)]  # fmt: skip
    (scene / "gyro.txt").write_text("".join(lines))
    monkeypatch.setattr(s34_real, "RAW", tmp_path)
    times = np.arange(0, 50, 5) * 1e-3
    meta = {"times_ns": [round(t * 1e9) for t in times], "raw_rates": [[0.0] * 3] * len(times)}
    got = np.asarray(s34_real.corrected_meta(meta, "001", corr)["raw_rates"])
    np.testing.assert_allclose(got, truth(times) @ a, atol=1e-9)


def test_the_torch_field_is_the_generator_field_and_carries_gradients():
    """§34 arm C: native_field ≡ fair_field (the vendored numpy generator), with and without a
    correction, on a non-square window; and pred gets a gradient through it."""
    g = geometry()
    pred = torch.randn(10, generator=torch.Generator().manual_seed(1)) * 0.5
    for p in (None, pred):
        want = kernel_set.fair_field(g, 7, 2, 4, (64, 96), p)
        got = kernel_set.native_field(g, 7, 2, 4, (64, 96), p)
        torch.testing.assert_close(got, want, atol=2e-4, rtol=0)
    p = pred.clone().requires_grad_(True)
    kernel_set.native_field(g, 7, 2, 4, (64, 96), p).square().sum().backward()
    assert p.grad is not None and p.grad[[0, 1, 4, 7]].abs().min() > 0  # t_d, bias, OIS, dr


def test_the_real_adapter_rebuilds_the_native_trajectory():
    """Auditor Q2(a): a synthetic record's clean geometry, written as a gyro.txt-style raw IMU
    stream (raw = Aᵀ·c) and rebuilt by s34_real_pma.real_geometry, gives the native trajectory
    and masses (zero correction)."""
    from dataclasses import replace

    import s34_real_pma
    from r_factorial import AXES

    g = geometry()
    zero3 = torch.zeros(3, dtype=torch.float64)
    clean = replace(g, white=torch.zeros(11, 3, dtype=torch.float64),
                    noise=torch.zeros(11, 3, dtype=torch.float64), t_d=g.t_d * 0, bias=zero3,
                    ois=g.ois * 0 + 1, pivot=torch.zeros(2, dtype=torch.float64),
                    focal=g.focal * 0 + 1, dr=zero3, box=(0, 0))  # fmt: skip
    a = np.asarray(AXES, np.float64)
    t_ns = np.round(clean.times.numpy() * 1e9).astype(np.int64)
    frame_ns = np.round(clean.frame.numpy() * 1e9).astype(np.int64)
    raw = clean.rates.numpy() @ a  # c = A·raw with A a signed permutation
    built = s34_real_pma.real_geometry(t_ns, raw, frame_ns, AXES, clean.k.numpy())
    s = torch.tensor(1.0)
    for x, y in zip(kernel_set.trajectory(built, torch.zeros(10), s),
                    kernel_set.trajectory(clean, torch.zeros(10), s), strict=True):  # fmt: skip
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-6)
