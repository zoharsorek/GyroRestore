"""019 §19 factorial: 8 arms, and effects/interaction arithmetic on synthetic rows."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import r_factorial as f  # noqa: E402


def test_arms_and_effects():
    assert len(f.ARMS) == 8 and len({f.arm_name(*a) for a in f.ARMS}) == 8
    rng = np.random.default_rng(1)
    rows = []
    for i in range(6):
        r = {"scene": str(i)}
        for h, s, m in f.ARMS:  # topiq = 0.1*own + 0.2*dpir + 0.3*(own and dpir) + scene noise
            r[f.arm_name(h, s, m)] = {"topiq": 0.1 * (h == "own") + 0.2 * (s == "dpir")
                                      + 0.3 * (h == "own" and s == "dpir") + 0.01 * i}  # fmt: skip
        rows.append(r)
    e = f.effects(rows, "topiq", draws=200)
    assert (
        abs(e["H(own-b6)"]["mean"] - 0.25) < 1e-9
        and abs(e["solver(dpir-unrolled)"]["mean"] - 0.35) < 1e-9
    )
    assert abs(e["mask(none-light_y)"]["mean"]) < 1e-9 and abs(e["HxS"]["mean"] - 0.3) < 1e-9
    assert rng is not None
