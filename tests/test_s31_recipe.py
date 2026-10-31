import json
import sys
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s31_recipe as sr  # noqa: E402
from head_cache import write  # noqa: E402

from gyrorestore import perturb  # noqa: E402
from gyrorestore.recipe_head import SD, RecipeHead  # noqa: E402


def _shard(path, n, seed):
    """Learnable synthetic signal: bias_x shows up as the gyro's mean, t_d as the r0 level."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(n):
        bx, td = (
            float(torch.randn(1, generator=g)) * SD[1],
            float(torch.randn(1, generator=g)) * SD[0],
        )
        inputs = torch.zeros(9, 24, 32)
        inputs[3:6] = td / SD[0]
        gyro = torch.randn(3, 64, generator=g) * 0.3
        gyro[0] += bx / SD[1]
        p = asdict(perturb.Perturbation(t_d=td, bias=(bx, 0.0, 0.0)))
        rows.append({"case": i, "k": 0.5 if i % 2 else 0.1, "inputs": inputs.half(),
                     "sigma_n": 0.02, "gyro": gyro,
                     "perturbation": p | {"dr": (0.0, 0.0, 0.0)}})  # fmt: skip
    write(rows, path)


def test_train_learns_and_gate_r_runs(tmp_path, monkeypatch):
    _shard(tmp_path / "train_000.pt", 64, 0)
    _shard(tmp_path / "held_000.pt", 16, 1)
    monkeypatch.setattr(RecipeHead.__init__, "__defaults__", ((4, 8, 8, 8), 16, 32))  # tiny model
    out = tmp_path / "out"
    sr.train(Namespace(data=tmp_path, out=out, steps=200, batch=16, lr=3e-3))
    log = json.loads((out / "recipe_log.json").read_text())["log"]
    assert log[-1]["train_mse"] < 0.5 * log[0]["train_mse"]
    assert log[-1]["held_explained"]["bias_x"] > 0.5
    rec = sr.gate_r(Namespace(data=tmp_path, ckpt=out / "recipe.pt", record=tmp_path / "r.json"))
    assert rec["n"] == 16 and json.loads((tmp_path / "r.json").read_text())["n"] == 16


def test_loader_skips_old_grid_quant_shards(tmp_path):
    _shard(tmp_path / "train_000.pt", 2, 0)
    _shard(tmp_path / "train_quant_000.pt", 3, 0)
    assert len(sr.load(tmp_path, "train")) == 2


@pytest.mark.slow  # real-frame restoration gate: ~8 min on CPU
def test_restoration_gate_with_zero_init_recipe_is_zero():
    import r27_refiner as r27

    if not (r27.ROOT / "train").exists():
        pytest.skip("needs the S train data (SSD)")
    import s30_table as tab
    from monitor_cache import smoke_dev
    from s30_predictor import context

    ctx = context(torch.device("cpu"))
    case = tab.table_ids("held")[0]
    f = tab.frame_case(case, 0, *ctx)  # one frame solve builds the row (make_sample's fields)
    row = {"case": case, "draw": 0, "k": f.k, "perturbation": asdict(f.p),
           "inputs": tab.inputs_of(f), "sigma_n": f.sigma_n, "box": tab.window_of(f)[4],
           "gyro": torch.as_tensor(tab.gyro_of(case, f.p, ctx[1], ctx[2], 0))}  # fmt: skip
    rec = sr.restoration_gate([row], RecipeHead().eval(), ctx, smoke_dev(50)[:1])
    band = "R_a" if row["k"] > sr.GATE_K else "R_b"
    assert abs(rec[band]["mean_db"]) < 1e-3  # dr's rotvec round trip only
    assert rec["S50"]["mean_db"] == 0.0  # k = 0: the corrected Perturbation() is Perturbation()
    assert set(rec) >= {"R_a", "R_b", "S50", "R_pass"}
