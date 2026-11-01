import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s30_predictor as sp  # noqa: E402

from gyrorestore.predictor import (  # noqa: E402
    GRID_C,
    GRID_SIGMA,
    LOG_C,
    LOG_S,
    ParamPredictor,
    c_map,
    interp_table,
    sigma_map,
)

NS, NC = len(GRID_SIGMA), len(GRID_C)


def test_zero_init_is_e1_exactly():
    model = ParamPredictor()
    assert sum(p.numel() for p in model.parameters()) <= 300_000
    ls, lc = model(torch.randn(3, 9, 36, 64), torch.rand(3) * 0.05)
    assert torch.equal(ls, torch.full_like(ls, math.log(49)))
    assert torch.equal(lc, torch.zeros_like(lc))


def test_output_maps_stay_in_grid_and_are_smooth_at_zero():
    u = torch.linspace(-50, 50, 1001)
    s, c = sigma_map(u), c_map(u)
    assert s.min() >= LOG_S[0] - 1e-6 and s.max() <= LOG_S[-1] + 1e-6
    assert c.min() >= LOG_C[0] - 1e-6 and c.max() <= math.log(2) / 20 + 1e-6
    z = torch.zeros(1, requires_grad=True)
    (gs,) = torch.autograd.grad(sigma_map(z).sum(), z)
    (gc,) = torch.autograd.grad(c_map(z).sum(), z)
    assert abs(float(gs) - 1) < 1e-6 and abs(float(gc) - 0.5) < 1e-6


def test_interp_nodes_linearity_and_gradient():
    torch.manual_seed(0)
    table = torch.rand(2, NS, NC, dtype=torch.float64)
    for i in range(NS):
        for j in range(NC):
            v = interp_table(table, LOG_S[i].expand(2), LOG_C[j].expand(2))
            assert torch.allclose(v, table[:, i, j])
    mid = (LOG_S[2] + LOG_S[3]) / 2
    v = interp_table(table, mid.expand(2), LOG_C[1].expand(2))
    assert torch.allclose(v, (table[:, 2, 1] + table[:, 3, 1]) / 2)
    s = torch.tensor([3.1, 4.0], dtype=torch.float64, requires_grad=True)
    c = torch.tensor([-1.3, -0.4], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: interp_table(table, a, b), (s, c))


def _rows(n, k, seed=0, split_case=0):
    """Synthetic records: the optimum σ index follows input channel 7 (light_y) level."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for t in range(n):
        level = float(torch.rand(1, generator=g))
        inputs = torch.zeros(9, 12, 16)
        inputs[7] = level
        best = 1 + 4 * level  # fractional σ index in [1, 5]
        si = torch.arange(NS, dtype=torch.float64)[:, None]
        ci = torch.arange(NC, dtype=torch.float64)[None]
        table = (si - best) ** 2 / 10 + (ci - (NC - 1)) ** 2 / 50
        rows.append({"case": split_case + t // 2, "k": k[t % len(k)], "inputs": inputs.half(),
                     "sigma_n": 0.03, "table_l1": table.float(), "table_psnr": (-table).float(),
                     "level": level})  # fmt: skip
    return rows


def test_training_moves_toward_the_input_dependent_optimum():
    rows = _rows(64, [0.5])
    torch.manual_seed(0)
    model = ParamPredictor(widths=(8, 8, 8, 8), hidden=16)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    inp, sig, tab = sp.stack(rows, "inputs"), torch.full((64,), 0.03), sp.stack(rows, "table_l1")
    start = float(interp_table(tab, *model(inp, sig)).mean().detach())
    for _ in range(300):
        loss = interp_table(tab, *model(inp, sig)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    ls, _ = model(inp, sig)
    level = torch.tensor([r["level"] for r in rows])
    assert float(loss.detach()) < start * 0.5
    assert np.corrcoef(ls.detach().numpy(), level.numpy())[0, 1] > 0.8


def test_fold_masks():
    rows = [{"k": k} for k in (0.0, 0.1, 0.149, 0.15, 0.7, 1.25, 1.26, 1.5)]
    for fold in ("a", "b"):
        inside, outside = sp.in_band(rows, fold, True), sp.in_band(rows, fold, False)
        assert len(inside) + len(outside) == len(rows)
        assert not {id(r) for r in inside} & {id(r) for r in outside}
    assert [r["k"] for r in sp.in_band(rows, "a", True)] == [0.0, 0.1, 0.149]
    assert [r["k"] for r in sp.in_band(rows, "b", True)] == [1.26, 1.5]
    assert sp.in_band(rows, "none", True) == []


def test_bootstrap_deterministic_and_gate_logic():
    gain, cases = np.linspace(-0.1, 0.5, 40), np.repeat(np.arange(20), 2)
    assert sp.bootstrap(gain, cases) == sp.bootstrap(gain, cases)
    assert sp.gate_unpassable(0.19) and not sp.gate_unpassable(0.2)


def test_fixed_point_finds_the_mean_minimiser():
    rows = _rows(16, [0.5])
    for r in rows:  # same optimum everywhere: σ node 3 (49), the last c node (1.0)
        si = torch.arange(NS, dtype=torch.float64)[:, None]
        r["table_l1"] = ((si - 3) ** 2 + (torch.arange(NC)[None] - (NC - 1)) ** 2).float()
    ls, lc = sp.fixed_point(sp.stack(rows, "table_l1"))
    assert abs(ls - math.log(49)) < 1e-9 and abs(lc) < 1e-9


def test_clamp_share_counts_each_edge():
    ls = torch.tensor([math.log(10), math.log(255), math.log(49), math.log(49)])
    lc = torch.tensor([math.log(0.02), 0.0, math.log(0.3), math.log(0.0201)])
    want = {"sigma_low": 0.25, "sigma_high": 0.25, "c_low": 0.5, "c_high": 0.25}
    assert sp.clamp_share(ls, lc) == want


def test_load_reads_table_shards_only(tmp_path):
    from head_cache import write

    for name in ("train_000", "train_quant_000", "train_inputs_000", "held_000", "held_full_000"):
        write([{"name": name}], tmp_path / f"{name}.pt")
    assert [r["name"] for r in sp.load(tmp_path, "train")] == ["train_000"]
    assert sorted(r["name"] for r in sp.load(tmp_path, "held")) == ["held_000", "held_full_000"]


def test_gate_scoring_runs_restore_pnp_never_the_shared_solve(monkeypatch):
    import s30_table as tab
    import test_s30_table as tt

    y, op, support, dru = tt._toy(3)
    sharp = (torch.rand(64, 64, 3, generator=torch.Generator().manual_seed(1)) * 255).numpy()
    sharp = sharp.astype(np.uint8)
    sigma_n = tt._sigma_n(y, support)

    def boom(*a, **k):
        raise AssertionError("gate scoring must not use shifted_solves")

    monkeypatch.setattr(tab, "shifted_solves", boom)
    monkeypatch.setattr(
        tab, "crop_case", lambda *a, **k: (y, op, support, sharp, sigma_n, None, None)
    )
    rows = [
        {"case": 1, "draw": 0, "box": (0, 0, 9, 9)},
        {"case": 2, "draw": 0, "box": (0, 0, 9, 9)},
    ]
    ps = torch.tensor([math.log(49.0), math.log(300.0)])  # 300 → clamped to 255
    pc = torch.tensor([0.0, math.log(0.001)])  # 0.001 → clamped to 0.02
    pred, base = sp.score_restore_pnp(
        rows, ps, pc, (math.log(49.0), 0.0), (dru, None, None, None, None)
    )
    want = tab.gyroblur_metrics(tab.node(y, op, support, dru, sigma_n, 49, 1.0), sharp)["psnr_db"]
    assert pred[0] == base[0] == base[1] == want
    clamped = tab.node(y, op, support, dru, sigma_n, 255, 0.02)
    assert pred[1] == tab.gyroblur_metrics(clamped, sharp)["psnr_db"]


def test_log_every_and_descriptive_overfit_gap():
    assert sp.log_every(6000) == 500 and sp.log_every(40) == 2 and sp.log_every(3) == 1
    held = [1.0, 0.5, 0.6, 0.7, 0.8]  # minimum at step 200 of 1000, then train keeps falling 50 %
    steps, train = (100, 200, 400, 700, 1000), (1.0, 0.8, 0.6, 0.5, 0.4)
    log = [{"step": s, "tr": t, "hl": h} for s, t, h in zip(steps, train, held, strict=True)]
    assert sp.overfit(log, "tr", "hl", 1000) is True
    assert sp.overfit([{"step": 1, "tr": 1.0}], "tr", "hl", 10) is None  # no held curve


def test_valley_parameterisation_keeps_the_init_and_decouples_c_sigma2():
    """019 §32 item 7: valley=True leaves the init output bit-identical; near init the first
    output moves log σ with c·σ² fixed to first order, the second moves c alone."""
    from gyrorestore.predictor import ParamPredictor

    x, s, r = torch.rand(2, 9, 36, 64), torch.rand(2), torch.rand(2, 10)
    torch.manual_seed(0)
    plain = ParamPredictor(recipe_dim=10, sigma_max=140, init=(25, 0.35))
    torch.manual_seed(0)
    valley = ParamPredictor(recipe_dim=10, sigma_max=140, init=(25, 0.35), valley=True)
    assert all(torch.equal(a, b) for a, b in zip(plain(x, s, r), valley(x, s, r), strict=True))
    assert set(valley.state_dict()) == set(plain.state_dict())  # old checkpoints still load
    ls0, lc0 = valley(x, s, r)
    with torch.no_grad():
        valley.out.bias[0] += 1e-3
    ls, lc = valley(x, s, r)
    assert ((ls - ls0).abs() > 5e-4).all()
    assert ((lc + 2 * ls) - (lc0 + 2 * ls0)).abs().max() < 1e-5
    with torch.no_grad():
        valley.out.bias[0] -= 1e-3
        valley.out.bias[1] += 1e-3
    ls, lc = valley(x, s, r)
    assert torch.equal(ls, ls0) and ((lc - lc0).abs() > 1e-4).all()
