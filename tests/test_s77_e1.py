"""019 §77 E1: stream parity, crop-search order and crop-vs-full-frame field parity (train ids only;
no test pixels)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s77_e1  # noqa: E402

ssd = pytest.mark.skipif(not s77_e1.SSD_ROOT.exists(), reason="SSD not mounted")


def test_candidates_start_at_centre_on_even_grid():
    c = s77_e1.candidates()
    assert c[0] == (168, 448) and len(c) == len(set(c))
    assert all(
        t % 2 == 0 and lft % 2 == 0 and (t - 168) % 16 == 0 and (lft - 448) % 16 == 0
        for t, lft in c
    )


@ssd
def test_split_stream_matches_hprime_on_train():
    from gyrorestore import hprime

    a, b = s77_e1.split_stream(s77_e1.SSD_ROOT, "train"), hprime.stream(s77_e1.SSD_ROOT)
    assert a[0] == b[0] and np.array_equal(a[1][0], b[1][0]) and np.array_equal(a[1][1], b[1][1])


@ssd
def test_crop_field_equals_cropped_full_field():
    from s71_phase0 import gdn_field

    from gyrorestore import hprime

    stream = s77_e1.split_stream(s77_e1.SSD_ROOT, "train")
    case, (top, left) = 1479, (160, 432)
    h_crop, _ = hprime.poses(s77_e1.geometry(case, (top, left), stream))
    h_full, _ = hprime.poses(s77_e1.geometry(case, (0, 0), stream))
    crop = gdn_field(SimpleNamespace(homographies=h_crop), (384, 384))
    full = gdn_field(SimpleNamespace(homographies=h_full), (720, 1280))
    ref = full[:, top // 2 : (top + 384) // 2, left // 2 : (left + 384) // 2]
    assert torch.allclose(crop, ref, atol=1e-3)
