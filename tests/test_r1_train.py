"""019 §11 R1: crop operator conjugation and no eval leakage (the R1 trainer runs are retired)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import r1_train  # noqa: E402
from r1_train import crop_homographies  # noqa: E402

from gyrorestore.benchmark import K  # noqa: E402

DATA = ROOT / "data/GyroBlur-Synth/train/sharp"


def test_crop_conjugation_equals_a_shifted_principal_point():
    k = torch.tensor(K, dtype=torch.float64)
    angle = torch.tensor(0.01)
    r = torch.tensor(
        [
            [torch.cos(angle), -torch.sin(angle), 0.0],
            [torch.sin(angle), torch.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    r = r @ torch.tensor([[1.0, 0, 0.004], [0, 1, -0.003], [-0.004, 0.003, 1]], dtype=torch.float64)
    h = (k @ r @ torch.linalg.inv(k))[None]
    shifted = k.clone()
    shifted[0, 2] -= 300
    shifted[1, 2] -= 200
    want = shifted @ r @ torch.linalg.inv(shifted)
    assert torch.allclose(crop_homographies(h, 300, 200)[0], want, atol=1e-9)


@pytest.mark.skipif(not DATA.exists(), reason="S train data not mounted")
def test_training_ids_exclude_every_dev_id():
    from r1_train import train_ids

    dev = set(json.loads((ROOT / "reports/s-dev-split.json").read_text())["dev_ids"])
    ids = train_ids(ROOT / "data/GyroBlur-Synth")
    assert len(ids) == 4917 and not dev & set(ids)


def test_valid_mask_is_bit_identical_to_the_operator_mask():
    from s_fair_eval import SHAPE, converted

    from gyrorestore.motion_field import encode, generate
    from gyrorestore.operator import MotionBlur, valid_mask
    from gyrorestore.recipe import centre_shift

    t = (np.arange(11) * 4_761_905).astype(np.int64)
    w = np.tile([0.4, -0.3, 0.6], (11, 1)) + np.linspace(0, 0.2, 11)[:, None]
    for d in ([0.0, 0.0], [420.0, -310.0], [-499.0, 499.0]):
        poses = centre_shift(generate(t, w, K, SHAPE).point_homographies, np.array(d))
        h, wt = converted(encode(poses, SHAPE), "dense2px")
        want = MotionBlur(h.float(), wt.float(), SHAPE, cache_entries=0).mask
        assert torch.equal(valid_mask(h.float(), wt.float(), SHAPE), want)


def test_seed_tag_gives_a_disjoint_stream_and_r1_default_is_unchanged():
    from s_fair_eval import stream

    root = ROOT / "data/GyroBlur-Synth"
    if not (root / "train/sharp").exists():
        pytest.skip("S train not available")
    ids = r1_train.train_ids(root)[:1]
    starts, st = stream(root)
    r1 = r1_train.FairSamples(root, ids, starts, st, 0, 128)
    assert r1.tag == 2_000_000  # R1's stream, as run
    a, b = r1[0], r1_train.FairSamples(root, ids, starts, st, 0, 128, 3_000_000)[0]
    assert not torch.equal(a["h"], b["h"])


def test_training_light_is_full_frame_light_y_then_cropped():
    """§13: full-frame light, then cropped, equals the eval mask's crop (no truncation)."""
    from s_fair_eval import light_y

    full = torch.zeros(64, 64, 3)
    full[30, 33, 0] = 0.99  # saturated 1 px left of the crop (columns 34+)
    ds = r1_train.FairSamples(None, [], None, None, 0, 32, light="y")
    window = (slice(16, 48), slice(34, 66))
    got = ds.saturation(full, None)[window]
    assert np.array_equal(got, light_y(full)[window]) and got[14, :2].any()
    assert not light_y(full[window])[14, :2].any()  # computing on the crop would truncate
