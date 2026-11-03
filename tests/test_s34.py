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
