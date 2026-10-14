"""015 A4 blur-model score scan: grid, sparsity measure and the frozen pass/choice rule."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from blur_score_scan import SCORES, judge, points, sparsity  # noqa: E402


def bowl(depth, centre_ms=0.0, rot=1.2):
    """Synthetic case: every score is 1 + depth * (t_d - centre)^2 / 100; rotation = rot."""
    rows = {}
    for label, _ in points(0):
        if label.startswith("td"):
            v = 1 + depth * (float(label[2:]) - centre_ms) ** 2 / 100
        else:
            v = rot
        rows[label] = {s: v for s in SCORES}
    return rows


def test_grid_has_17_td_points_and_two_rotations_on_the_axis():
    pts = points(2)
    assert len(pts) == 19 and pts[8][0] == "td+0" and pts[8][1].abs().sum() == 0
    assert pts[-1][0] == "rot+1" and pts[-1][1][6] > 0 and pts[-1][1][:6].abs().sum() == 0


def test_a_clear_bowl_at_the_truth_passes():
    out, choice = judge([bowl(1.0)] * 3)
    assert all(out[s]["pass"] for s in SCORES) and choice in SCORES


def test_a_shallow_bowl_fails_the_rise():
    out, choice = judge([bowl(0.04)] * 3)  # +4 % at +-10 ms
    assert not any(out[s]["pass"] for s in SCORES) and choice is None


def test_one_case_off_by_two_steps_fails():
    out, _ = judge([bowl(1.0), bowl(1.0), bowl(1.0, centre_ms=5.0)])
    assert not out["red"]["pass"]


def test_one_step_off_still_passes():
    out, _ = judge([bowl(1.0, centre_ms=2.5)] * 3)
    assert out["red"]["pass"]


def test_a_flat_rotation_fails():
    out, _ = judge([bowl(1.0, rot=1.01)] * 3)
    assert not out["red"]["pass"]


def test_choice_is_the_largest_worst_case_rise():
    cases = [bowl(1.0) for _ in range(3)]
    for rows in cases:
        for k in rows:
            rows[k]["denoiser"] = rows[k]["red"] ** 2  # deeper bowl
    _, choice = judge(cases)
    assert choice == "denoiser"


def test_sparsity_is_lower_for_a_sharper_edge():
    support = torch.ones(32, 32, dtype=torch.bool)
    ramp = torch.linspace(0, 1, 32)
    sharp = (ramp > 0.5).float().expand(3, 32, 32)
    soft = ramp.expand(3, 32, 32)
    assert sparsity(sharp, support) < sparsity(soft, support)
