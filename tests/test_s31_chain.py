import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s31_chain  # noqa: E402
from test_s30_table import _toy  # noqa: E402

from gyrorestore.predictor import ParamPredictor  # noqa: E402
from gyrorestore.recipe_head import RecipeHead  # noqa: E402


def test_blocks_off_is_the_1_step_early_stop_bit_for_bit():
    y, op, support, dru = _toy(3)
    light = ~support & op.mask.numpy()
    out, info = s31_chain.chain(y, light, lambda corr: op, torch.zeros(3, 64), dru)
    want, _, _, _ = r27.e1_solve(y, op, op.mask.numpy() & ~light, dru)
    assert torch.equal(out["e1"], want) and torch.equal(out["predictor"], want)
    assert info["corr"] is None and (info["sigma255"], info["c"]) == (49, 1.0)


def test_zero_init_blocks_start_at_the_1_step_early_stop():
    y, op, support, dru = _toy(4)
    light = ~support & op.mask.numpy()
    seen = []

    def build(corr):
        seen.append(corr)
        return op

    torch.manual_seed(0)
    refiner = r27.Refiner1().eval()
    out, info = s31_chain.chain(y, light, build, torch.randn(3, 64), dru, RecipeHead().eval(),
                                ParamPredictor().eval(), refiner=refiner)  # fmt: skip
    assert seen[0] is None and all(abs(v) < 1e-12 for v in seen[1]["bias"])
    assert abs(info["sigma255"] - 49) < 1e-4 and abs(info["c"] - 1) < 1e-6
    torch.testing.assert_close(out["predictor"], out["e1"], atol=1e-5, rtol=0)
    assert torch.equal(out["full"], out["predictor"])  # zero-init refiner adds exactly 0
