"""G7 analysis software: paired groups, training seeds and multiplicity fixtures."""

import numpy as np
import pytest

from gyrorestore.analysis import holm, paired_groups


def records():
    return [
        {
            "id": f"{group}/{frame}",
            "group": str(group),
            "seed": seed,
            "ours": 30 + group + seed * 0.1,
            "baseline": 30.0,
        }
        for seed in (0, 1, 2)
        for group in (1, 2, 3)
        for frame in range(group)
    ]


def test_group_weighting_seed_variation_and_replay():
    result = paired_groups(records(), draws=10000, seed=11)
    assert result == paired_groups(records(), draws=10000, seed=11)
    assert result["group_mean_difference"] == pytest.approx(2.1)
    assert result["frame_mean_difference"] == pytest.approx(14 / 6 + 0.1)
    assert result["training_seed_sd"] == pytest.approx(0.1)
    assert result["lower_one_sided_95"] > 1
    assert result["upper_one_sided_95"] <= 3.1 + 1e-12
    assert result["groups"] == 3 and result["frames_per_seed"] == 6
    assert result["bootstrap_draws"] == 10000


def test_single_seed_no_fake_seed_variation():
    result = paired_groups([r for r in records() if r["seed"] == 0], draws=100, seed=0)
    assert result["training_seed_sd"] is None


@pytest.mark.parametrize(
    "mode", ["duplicate", "single_group", "unbalanced", "nonfinite", "changed_group", "empty"]
)
def test_reject_invalid_population(mode):
    rows = records()
    if mode == "duplicate":
        rows.append(dict(rows[0]))
    if mode == "single_group":
        for row in rows:
            row["group"] = "one campaign"
    if mode == "unbalanced":
        rows.pop()
    if mode == "nonfinite":
        rows[0]["ours"] = float("inf")
    if mode == "changed_group":
        rows[-1]["group"] = "wrong"
    if mode == "empty":
        rows = []
    with pytest.raises(ValueError):
        paired_groups(rows, draws=100, seed=0)


def test_holm_known_values_and_arguments():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(holm([0.8, 0.9]), [1, 1])
    for values in ([], [-0.1], [float("nan")]):
        with pytest.raises(ValueError):
            holm(values)
    with pytest.raises(ValueError):
        paired_groups(records(), draws=0, seed=0)
