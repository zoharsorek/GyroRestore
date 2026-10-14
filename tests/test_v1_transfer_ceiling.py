"""018 A8 / 019 §7 readings on synthetic rows: every zone, the CI and the pairing."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from v1_transfer_ceiling import reading, summarise  # noqa: E402


def rows(first, second, gains, n=20):
    base = 28 + np.random.default_rng(0).normal(0, 1, n)
    gains = np.broadcast_to(gains, n)
    return [
        {
            "b0": {"psnr_db": b - 0.5, "ssim": 0.7},
            first: {"psnr_db": b, "ssim": 0.75, "nonconverged": 0},
            second: {"psnr_db": b + g, "ssim": 0.76, "nonconverged": 1},
        }
        for b, g in zip(base, gains, strict=True)
    ]


@pytest.mark.parametrize(
    "mean,expected",
    [(0.6, "TRANSFERS"), (-0.6, "OVERFIT"), (0.1, "NEUTRAL"), (-0.1, "NEUTRAL")],
)
def test_transfer_zones(mean, expected):
    gains = mean + np.random.default_rng(1).normal(0, 0.1, 20)
    assert summarise("transfer", rows("frozen", "finetuned", gains))["reading"] == expected


def test_ceiling_zones_and_pairing():
    out = summarise("ceiling", rows("a2", "oracle", 0.5))
    assert out["reading"] == "PASS" and out["delta"] == pytest.approx(0.5)
    assert out["improved"] == 1.0 and out["ssim"] == pytest.approx(0.01)
    assert out["minus_b0"]["a2"] == pytest.approx(0.5) and out["nonconverged"]["oracle"] == 20
    assert summarise("ceiling", rows("a2", "oracle", 0.2))["reading"] == "FAIL"


def test_a_large_mean_carried_by_one_frame_is_not_a_pass():
    gains = np.r_[8.0, np.full(19, -0.1)]
    out = summarise("ceiling", rows("a2", "oracle", gains))
    assert out["delta"] >= 0.3 and out["ci"][0] <= 0 and out["reading"] == "FAIL"


def test_boundaries_are_as_frozen():
    assert reading("ceiling", 0.3, [0.01, 1]) == "PASS"
    assert reading("ceiling", 0.2999, [0.01, 1]) == "FAIL"
    assert reading("transfer", 0.3, [0.0, 1]) == "NEUTRAL"
    assert reading("transfer", -0.3, [-1, -0.01]) == "OVERFIT"
    assert reading("transfer", -0.3, [-1, 0.0]) == "NEUTRAL"


def test_a_failed_fit_gets_a_guarded_reading_with_zero_gain():
    data = rows("a2", "oracle", 0.4)
    for r in data:
        r["fit"] = {"floor_ratio": 0.7}
    data[0]["fit"]["floor_ratio"] = 1.2
    data[0]["oracle"]["psnr_db"] = data[0]["a2"]["psnr_db"] - 6  # the failed fit hurts
    out = summarise("ceiling", data)
    assert out["failed_fits"] == [0] and out["reading"] == "FAIL"
    assert out["guarded"]["delta"] == pytest.approx(0.4 * 19 / 20)
    assert out["guarded"]["reading"] == "PASS"
    assert "guarded" not in summarise("ceiling", rows("a2", "oracle", 0.4))
