"""Prevent sealed-set overlap and a misleading first-stage comparison."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s70_controls import monitor_ids, stage_one_matches


def test_scope_and_one_stage_equivalence():
    splits = dict(monitor=[str(i) for i in range(20)], sealed=["sealed"], calibration=["cal"])
    assert monitor_ids(splits) == splits["monitor"]
    for sigma in [0.001, 0.005, 0.03, 0.1]:
        assert stage_one_matches(sigma)
    with pytest.raises(ValueError, match="unique"):
        monitor_ids(splits | dict(monitor=["x"] * 20))
    with pytest.raises(ValueError, match="unique"):
        monitor_ids(splits | dict(monitor=[]))
    with pytest.raises(ValueError, match="overlaps"):
        monitor_ids(splits | dict(sealed=["1"]))
