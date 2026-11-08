"""§40 draw isolation and preregistered joint development gate."""

import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s40_multi_corruption import ACTIVE, development_gate, draw_parameters  # noqa: E402

from gyrorestore.perturb import Perturbation  # noqa: E402
from gyrorestore.recipe_head import labels  # noqa: E402


def test_draws_are_split_specific_reproducible_and_preserve_nuisance():
    p = Perturbation(ois=1, focal=1.02, pivot=(10, -3), white=0.2)
    draws = [
        draw_parameters(p, 4541, split, i)
        for split, i in [("train", 0), ("train", 1), ("fresh", 0)]
    ]
    assert draws[0] == draw_parameters(p, 4541, "train", 0)
    assert len({tuple(labels(asdict(d)).tolist()) for d in draws}) == 3
    for d in draws:
        assert labels(asdict(d))[list(ACTIVE)].abs().max() <= 2.5
        for key, value in asdict(p).items():
            if key not in {"t_d", "bias", "dr"}:
                assert asdict(d)[key] == value


def test_parameter_gain_alone_cannot_pass_gate():
    ref = {"parameter_mse": 1, "field_mae_px": 1, "psnr": 25}
    multi = {"parameter_mse": 0.8, "field_mae_px": 0.9, "psnr": 25.1}
    summary = {"fresh": {"initial": ref, "single": ref, "multi": multi}}
    assert development_gate(summary)
    multi["psnr"] = 25
    assert not development_gate(summary)
