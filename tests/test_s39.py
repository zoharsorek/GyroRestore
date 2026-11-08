"""§39 exact exposure and independent aggregation reference."""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s39_matched_exposure import CONFIG, order, summarize  # noqa: E402


def test_matched_exposure_visits_every_frame_exactly_500_times():
    counts = Counter(order(CONFIG["frames"], CONFIG["steps"]))
    assert counts == dict.fromkeys(range(16), 500)


def test_summary_keeps_fresh_failure_separate_from_fit_pass():
    rows = []
    for split in ("fit", "fresh"):
        for arm in ("zero", "oracle", "initial", "calibration", "mse"):
            value = 0.05 if split == "fit" and arm == "mse" else 1.0
            for multiplier in (0.5, 1.5):
                rows.append(
                    {
                        "split": split,
                        "arm": arm,
                        "parameter_mse": value * multiplier,
                        "field_mae_px": 2,
                        "image_l1": 0.1,
                        "psnr": 20,
                        "parameter_error_sd": [2] * 7,
                    }
                )
    summary = summarize(rows)
    assert summary["fit"]["mse"]["mse_ratio_to_initial"] == pytest.approx(0.05)
    assert summary["fit"]["mse"]["passes_90pct_reduction"]
    assert not summary["fresh"]["mse"]["passes_90pct_reduction"]
    assert set(summary["fit"]["mse"]["per_field_mse_sd"].values()) == {4}
    with pytest.raises(ValueError):
        summarize([])
