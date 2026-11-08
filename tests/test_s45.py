"""§45 cannot pass a transfer screen on one large outlier or reuse excluded groups."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s45_broader_pilot import select, transfer_screen  # noqa: E402


def test_single_large_gain_cannot_pass_screen():
    assert not transfer_screen([8.5, -1, -1, -1, 0, 0, 0, 0], 0.5, 1)
    assert transfer_screen([0.2] * 6 + [-0.01] * 2, 0.5, 1)
    assert not transfer_screen([0.2] * 8, 1.1, 1)


def test_selection_uses_components_and_starts_without_fallback():
    scenes = {str(i): i for i in range(1, 21)}
    scenes["2"] = scenes["1"]
    starts = list(range(20))
    starts[2] = starts[0]
    chosen = select(range(1, 21), [1], scenes, starts, 8, 4501)
    assert chosen == select(range(1, 21), [1], scenes, starts, 8, 4501)
    assert not set(chosen) & {1, 2, 3}
    with pytest.raises(ValueError, match="no relaxed fallback"):
        select(range(1, 4), [1], scenes, starts, 8, 4501)
