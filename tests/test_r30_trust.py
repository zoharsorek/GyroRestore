import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import r30_trust as r30  # noqa: E402


def test_step0_weight_is_uniform_0982_and_in_range():
    with torch.no_grad():
        w = r30.TrustNet()(torch.randn(2, 5, 64, 96))
    expected = r30.FLOOR_W + (1 - r30.FLOOR_W) * torch.sigmoid(torch.tensor(r30.BIAS))
    assert torch.allclose(w, expected.expand_as(w)) and abs(float(expected) - 0.982) < 1e-3
    assert bool(((w > 0) & (w <= 1)).all())
    assert w.shape == (2, 1, 64, 96)  # one trust value per pixel (the L4 smoke found 3)


def test_engagement_splits_edges_from_rest():
    proxy = np.zeros((10, 10))
    proxy[:, 9] = 5.0  # the strong-edge band (top 10 %)
    w = np.ones((10, 10))
    w[:, 9] = 0.1
    e = r30.engagement(w, proxy, np.ones((10, 10), bool))
    assert e["lt_0.5_edges"] == 1.0 and e["lt_0.5_rest"] == 0.0 and abs(e["lt_0.5"] - 0.1) < 1e-9


def test_select_tie_breaks_larger_sigma_then_c_and_flags_edges():
    means = {(15, 0.5): 20.00, (49, 0.5): 19.97, (49, 0.7): 19.96, (70, 0.5): 19.0}
    best, edges = r30.select(means)
    assert best == (49, 0.7) and edges == []  # within 0.05 dB → larger σ, then larger c
    best, edges = r30.select({(15, 0.5): 20.0, (49, 0.5): 19.0, (15, 0.7): 18.0})
    assert best == (15, 0.5) and set(edges) == {"sigma_low", "c_low"}
    assert r30.select({(15, None): 19.0, (49, None): 21.4})[1] == ["sigma_high"]
    assert r30.extend([10, 15, 70], [0.25, 0.5], ["sigma_low", "sigma_high", "c_low"]) == (
        [6.67, 10, 15, 70, 326.67],
        [0.175, 0.25, 0.5],
    )
    assert r30.extend([10, 15], [0.06], ["c_low"])[1][0] == 0.05  # floor


def test_auc_by_ranks():
    assert r30.auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert r30.auc(np.array([1.0]), np.array([1.0])) == 0.5


def test_pilot_stats_perfect_net_passes_and_constant_fails():
    rng = np.random.default_rng(1)
    rows, perfect = [], []
    for case in range(6):
        for draw in range(2):
            t = np.ones((40, 40), np.float32)
            t[rng.integers(0, 40, 60), rng.integers(0, 40, 60)] = rng.uniform(0.05, 0.4, 60)
            t[: 4 + case, :] *= 0.3 + 0.1 * draw  # per-frame magnitude varies
            proxy = rng.uniform(0, 1, (40, 40)).astype(np.float32)  # edges carry no H-error signal
            inputs = torch.zeros(5, 40, 40)
            inputs[1] = torch.from_numpy(proxy)
            rows.append({"case": case, "target": torch.from_numpy(t), "inputs": inputs,
                         "support": torch.ones(40, 40, dtype=torch.bool)})  # fmt: skip
            perfect.append(t.copy())
    good = r30.pilot_stats(rows, perfect, 0.9)
    assert good["C1"]["pass"] and good["C2a"]["pass"] and good["C2b"]["pass"]
    flat = r30.pilot_stats(rows, [np.full((40, 40), 0.9, np.float32)] * len(rows), 0.9)
    assert not flat["C1"]["pass"] and not flat["C2a"]["pass"]


def test_oracle_stats_gap_and_decision():
    cells = {f"{s}_{c}": 19.0 for s in r30.GRID for c in r30.C_GRID}
    flat = [{"case": i, "psnr": dict(cells)} for i in range(10)]
    st = r30.oracle_stats(flat, resamples=50)
    assert st["selected"]["mean"] == 0 and not st["step2_worth_building"]
    big = []
    for i in range(10):
        p = dict(cells)
        p["10_1.0"] = 20.0  # each frame's own best is 1 dB above both references
        big.append({"case": i, "psnr": p})
    st = r30.oracle_stats(big, resamples=50)
    assert abs(st["sigma_only"]["mean"] - 1.0) < 1e-9 and st["step2_worth_building"]
    assert st["selected"]["p90"] == 1.0 and st["n_frames"] == 10
