"""019 §17: GyroBlur-Real evaluation path (B6's field -> our H), splits, gate, domain."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import r_eval  # noqa: E402

from gyrorestore.motion_field import decode, encode, generate  # noqa: E402

DATA = ROOT / r_eval.DATA
needs_data = pytest.mark.skipif(not (DATA / "003.json").exists(), reason="needs the R prep")


def test_codec_round_trip_at_r_geometry():
    t = np.arange(11, dtype=np.int64) * 5_000_000
    w = np.stack(
        [0.6 * np.sin(np.arange(11) / 3), 0.4 * np.cos(np.arange(11) / 4), 0.2 * np.ones(11)], 1
    )
    field = generate(t, w, r_eval.K_R, r_eval.SHAPE)
    assert field.vectors.shape == (500, 380, 16)
    np.testing.assert_allclose(
        encode(field.point_homographies, r_eval.SHAPE), field.vectors, atol=1e-3
    )
    back = decode(field.vectors).point_homographies
    p = np.array([[x, y, 1.0] for x in (0, 380, 759) for y in (0, 500, 999)])
    q = lambda hs: np.einsum("kij,nj->kni", hs, p)  # noqa: E731
    a, b = q(field.point_homographies), q(back)
    assert np.abs(a[..., :2] / a[..., 2:] - b[..., :2] / b[..., 2:]).max() < 0.05


@needs_data
def test_b6_field_builds_an_r_operator():
    meta = json.loads((DATA / "003.json").read_text())
    op = r_eval.operator(meta, "dense2px", torch.device("cpu"))
    assert tuple(op.mask.shape) == r_eval.SHAPE and op.mask.float().mean() > 0.5


@needs_data
def test_r_input_is_linear_like_s():
    """R's y is the raw (gamma 1) prep PNG / 255, the same linear /255 convention as S's PNGs."""
    _, y = r_eval.load(DATA, "003", torch.device("cpu"))
    png = np.asarray(Image.open(DATA / "003.png").convert("RGB"), np.float32) / 255
    assert torch.equal(y, torch.from_numpy(png).permute(2, 0, 1))
    assert (
        r_eval.light_y(torch.ones(4, 4, 3)).all()
        and not r_eval.light_y(torch.full((4, 4, 3), 0.9)).any()
    )


def test_splits_are_10_20_69_disjoint():
    s = json.loads((ROOT / r_eval.SPLITS).read_text())
    sets = [set(s[k]) for k in ("calibration", "monitor", "sealed")]
    assert [len(x) for x in sets] == [10, 20, 69] and len(set.union(*sets)) == 99


def test_unshift_gate_rule():
    assert r_eval.decide(20.0) == "unshift" and r_eval.decide(20.01) == "dense2px"


@needs_data
def test_r20_zero_recipe_correction_is_the_frozen_operator():
    from r_gyroblur_real import operator

    from gyrorestore import perturb

    meta = json.loads((DATA / "003.json").read_text())
    axes, cpu = np.diag([1.0, -1.0, -1.0]), torch.device("cpu")
    base, n = operator(meta, axes, r_eval.SHAPE, cpu)
    got, m = operator(meta, axes, r_eval.SHAPE, cpu, corr=perturb.no_correction())
    assert n == m and torch.equal(got.homographies, base.homographies)
    assert torch.equal(got.weights, base.weights)
