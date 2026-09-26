"""RSBlur synthesis: provenance, noiseless identity, saturation, draws, noise statistics."""

import json

import numpy as np
import pytest
import torch

from gyrorestore import rsblur


def test_matrices_are_verified_and_inverse_pairs(tmp_path, monkeypatch):
    ccm, lin2xyz, xyz2lin = rsblur.matrices()
    torch.testing.assert_close(lin2xyz @ xyz2lin, torch.eye(3), atol=1e-6, rtol=0)
    assert ccm.shape == (3, 3)
    (tmp_path / "RSBlur").mkdir()
    for name, _ in rsblur.MATRICES:
        (tmp_path / "RSBlur" / name).write_bytes(b"changed")
    digests = {f"RSBlur/{n}": "0" * 64 for n, _ in rsblur.MATRICES}
    (tmp_path / "ORIGIN.json").write_text(json.dumps({"binary_files": digests}))
    monkeypatch.setattr(rsblur, "VENDOR", tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        rsblur.matrices()


def test_noiseless_unsaturated_round_trip_is_identity_where_unclipped():
    mats = rsblur.matrices()
    blur = torch.rand(8, 9, 3) * 0.3 + 0.1
    draw = rsblur.Draw(alpha=4.0, shot=1e-4, read=1e-6, gain_r=2.0, gain_b=1.7)
    out = rsblur.synthesize(blur, torch.zeros_like(blur), draw, mats, noise=False)
    torch.testing.assert_close(out, blur, atol=1e-5, rtol=0)


def test_saturation_is_added_then_clipped():
    mats = rsblur.matrices()
    blur, mask = torch.full((4, 4, 3), 0.2), torch.zeros(4, 4, 3)
    mask[0, 0] = 1.0
    draw = rsblur.Draw(alpha=3.0, shot=1e-4, read=1e-6, gain_r=2.0, gain_b=1.7)
    out = rsblur.synthesize(blur, mask, draw, mats, noise=False)
    assert torch.all(out[0, 0] > 0.9) and torch.allclose(out[1:], blur[1:], atol=1e-5)
    with pytest.raises(ValueError, match="shape"):
        rsblur.synthesize(blur, mask[..., :2], draw, mats)


def test_draws_follow_train_ranges_and_are_reproducible():
    a = [rsblur.sample(np.random.default_rng(7)) for _ in range(2)]
    assert a[0] == a[1]
    draws = [rsblur.sample(np.random.default_rng(i)) for i in range(200)]
    assert all(
        3 <= d.alpha <= 5 and 1.9 <= d.gain_r <= 2.4 and 1.5 <= d.gain_b <= 1.9 for d in draws
    )
    shots = np.log2([d.shot for d in draws])
    assert rsblur.SHOT_LOG[0] <= shots.min() and shots.max() <= rsblur.SHOT_LOG[1]


def test_noise_is_zero_mean_signal_dependent_and_seeded():
    mats = rsblur.matrices()
    draw = rsblur.Draw(alpha=0.0, shot=2**-9.5, read=2**-19.9, gain_r=2.0, gain_b=1.7)
    runs = []
    for seed in (1, 1, 2):
        g = torch.Generator().manual_seed(seed)
        dark = rsblur.synthesize(
            torch.full((256, 256, 3), 0.05), torch.zeros(256, 256, 3), draw, mats, g
        )
        runs.append(dark)
    assert torch.equal(runs[0], runs[1]) and not torch.equal(runs[0], runs[2])
    g = torch.Generator().manual_seed(3)
    bright = rsblur.synthesize(
        torch.full((256, 256, 3), 0.4), torch.zeros(256, 256, 3), draw, mats, g
    )
    assert abs(float(runs[0].mean()) - 0.05) < 2e-3 and abs(float(bright.mean()) - 0.4) < 2e-3
    assert float(bright.std()) > float(runs[0].std())  # shot noise grows with signal
