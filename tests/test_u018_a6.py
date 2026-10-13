"""018 A6 analysis on synthetic run logs: every verdict zone, the CI and the rising test."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from u018_a6_analysis import analyse, bootstrap, verdict  # noqa: E402


def row(case, psnr):
    return {"id": case, "psnr": psnr, "ssim": psnr / 100, "support": psnr, "border": None,
            "light": psnr - 5}  # fmt: skip


def report(gains, rising=0.1, n=150, seed=0):
    rng = np.random.default_rng(seed)
    base = 21 + rng.normal(0, 2, n)
    gains = np.broadcast_to(gains, n)
    evals = [
        ("init", base),
        ("two_thirds", base + gains - rising),
        ("end", base + gains),
    ]
    return {"evals": [{"label": k, "rows": [row(i, float(v)) for i, v in enumerate(p)]}
                      for k, p in evals], "criterion": {"end_minus_b6": -4.0}}  # fmt: skip


@pytest.mark.parametrize(
    "gains,rising,expected",
    [
        (0.7, 0.1, "success"),
        (0.7, -0.1, "between"),  # D >= 0.5 and CI > 0, but not still rising
        (0.3, 0.1, "weak"),
        (0.1, 0.1, "null"),
    ],
)
def test_each_zone_from_a_constant_gain(gains, rising, expected):
    gains = gains + np.random.default_rng(1).normal(0, 0.2, 150)
    assert analyse(report(gains, rising), [])["verdict"] == expected


def test_a_large_mean_with_a_ci_through_zero_is_null():
    out = analyse(report(np.r_[9.0, np.full(11, -0.2)], n=12), [])  # one outlier carries D
    assert out["delta"] >= 0.5 and out["ci"][0] <= 0 and out["verdict"] == "null"


def test_verdict_boundaries_are_as_frozen():
    assert verdict(0.5, 0.01, True) == "success"
    assert verdict(0.4999, 0.01, True) == "weak"
    assert verdict(0.2, 0.01, False) == "weak"
    assert verdict(0.1999, 0.5, True) == "null"
    assert verdict(0.6, 0.0, True) == "null"


def test_bootstrap_is_seeded_and_brackets_the_mean():
    a, b = bootstrap([1, 2, 3, 4]), bootstrap([1, 2, 3, 4])
    assert a == b and a[1][0] <= a[0] <= a[1][1]


def test_oracle_pairs_and_ratio_of_means():
    rep = report(0.5)
    rows = [{"id": c, "psnr": rep["evals"][0]["rows"][c]["psnr"] + 1.0} for c in (3, 7)]
    rows.append({"id": 9, "psnr": 0.0, "blind": True})  # smoke rows are excluded
    out = analyse(rep, rows)["oracle"]
    assert out["n"] == 2 and out["oracle"]["mean"] == pytest.approx(1.0)
    assert out["ratio_of_means"] == pytest.approx(0.5)


def test_mismatched_case_sets_are_refused():
    rep = report(0.5)
    rep["evals"][1]["rows"] = rep["evals"][1]["rows"][:-1]
    with pytest.raises(ValueError):
        analyse(rep, [])


def test_ratio_is_not_applicable_when_the_oracle_ci_includes_zero():
    rep = report(0.5)
    init = rep["evals"][0]["rows"]
    rows = [{"id": c, "psnr": init[c]["psnr"] + d} for c, d in ((3, 0.1), (7, -0.1))]
    assert analyse(rep, rows)["oracle"]["ratio_of_means"] == "n/a (oracle CI includes 0)"
