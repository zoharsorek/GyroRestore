import numpy as np
import torch

from gyrorestore import rsblur
from gyrorestore.training.datasets.exact_h import observe


def test_observe_kinds():
    rec = dict(blur=torch.rand(3, 16, 16), sat=torch.zeros(3, 16, 16), hx=torch.rand(3, 16, 16),
               support=torch.zeros(16, 16, dtype=torch.bool))  # fmt: skip
    rec["support"][4:12, 4:12] = True
    mats = rsblur.matrices()
    y = observe(rec, "dataset", np.random.default_rng(0), mats)
    assert y.shape == (3, 16, 16) and y.isfinite().all() and 0 <= y.min() and y.max() <= 1
    c = observe(rec, "consistent", np.random.default_rng(1), mats, gaussian=(0.0,))
    torch.testing.assert_close(c[:, 4:12, 4:12], rec["hx"][:, 4:12, 4:12])
    torch.testing.assert_close(c[:, :4], rec["blur"][:, :4])


def test_select_respects_bands_and_hashes():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
    from s77p_prior import select

    hashes = {c: np.array([c % 2] * 64, bool) for c in range(1, 101)}
    seg = {c: c // 30 for c in range(1, 101)}
    counts, got = select(np.arange(1, 101), [(10, 20)], [hashes[2]], hashes.get,
                         np.random.default_rng(0), seg, {3})  # fmt: skip
    got = list(got)
    assert got and all(not 10 <= c <= 20 and c % 2 and seg[c] != 3 for c in got)
    assert counts["segment"] > 0 and counts["band"] > 0 and counts["dhash"] > 0
