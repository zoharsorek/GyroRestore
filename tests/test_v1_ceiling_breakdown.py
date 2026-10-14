"""019 §7b ceiling breakdown: swap-in/out variants and the descriptive summary."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from v1_ceiling_breakdown import GROUPS, summarise, variants  # noqa: E402


def test_variants_swap_exactly_one_group():
    base = torch.zeros(7, dtype=torch.float64)
    base[0] = 0.005
    oracle = torch.arange(1, 8, dtype=torch.float64)
    ow = torch.ones(3, dtype=torch.float64)
    v = {label: (n, w) for label, n, w in variants(base, oracle, ow)}
    assert len(v) == 8
    n, w = v["in_dr"]
    assert torch.equal(n[4:7], oracle[4:7]) and torch.equal(n[:4], base[:4]) and w is None
    n, w = v["out_dr"]
    assert torch.equal(n[4:7], base[4:7]) and torch.equal(n[:4], oracle[:4]) and w is ow
    n, w = v["in_w"]
    assert torch.equal(n, base) and w is ow
    n, w = v["out_w"]
    assert torch.equal(n, oracle) and w is None


def test_variants_do_not_alias_the_inputs():
    base, oracle = torch.zeros(7, dtype=torch.float64), torch.ones(7, dtype=torch.float64)
    for _, n, _ in variants(base, oracle, None):
        n += 5
    assert base.sum() == 0 and oracle.sum() == 7


def test_summary_additive_case():
    gains = {"t_d": 0.0, "b": 0.2, "dr": 1.0, "w": 0.3}
    rows = []
    for k in range(5):
        r = {"a2": 20.0 + k, "oracle": 21.5 + k}
        for g, d in gains.items():
            r[f"in_{g}"], r[f"out_{g}"] = r["a2"] + d, r["oracle"] - d
        rows.append(r)
    out = summarise(rows)
    assert out["sum_swap_in"] == pytest.approx(1.5) and out["full"]["mean"] == pytest.approx(1.5)
    assert out["groups"]["dr"]["swap_out"]["mean"] == pytest.approx(1.0)
    assert out["top_group_count"] == {"t_d": 0, "b": 0, "dr": 5, "w": 0}
    assert set(out["groups"]) == set(GROUPS)


def test_outputs_need_a_positive_ci_low_and_fall_back_to_joint():
    rows = [{"a2": 20.0 + k, "oracle": 21.5 + k} for k in range(6)]
    for k, r in enumerate(rows):
        for g in GROUPS:
            r[f"in_{g}"] = r["a2"] - 1.0  # every swap-in reliably hurts
            r[f"out_{g}"] = r["oracle"] + (0.1 if k % 2 else -0.1)  # swap-out CI spans 0
    out = summarise(rows)
    assert out["outputs"] == list(GROUPS) and out["note"] == "non-separable on n = 20"
    for r in rows:
        r["in_dr"] = r["a2"] + 1.0
    assert summarise(rows)["outputs"] == ["dr"]
