"""Ablation restoration and scalar optimization against an analytic bounded optimum."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s53_component_audit import paired_summary, zero_output
from s53_fit_trust import fit_trust


def test_ablation_restores_on_exception():
    layer = torch.nn.Linear(2, 2)
    old = {k: v.clone() for k, v in layer.state_dict().items()}
    with pytest.raises(RuntimeError), zero_output(layer):
        assert torch.count_nonzero(layer(torch.ones(1, 2))) == 0
        raise RuntimeError("interrupted diagnostic")
    assert all(torch.equal(v, old[k]) for k, v in layer.state_dict().items())


def test_scalar_reaches_known_boundary_without_changing_refiner():
    post = torch.nn.Module()
    post.trust = torch.nn.Parameter(torch.tensor(0.02))
    post.refiner = torch.nn.Conv2d(3, 3, 1, bias=False)
    with torch.no_grad():
        post.refiner.weight.copy_(torch.eye(3).reshape(3, 3, 1, 1))
    old = post.refiner.weight.clone()
    x = torch.full((1, 3, 4, 4), 0.2)
    denoised = torch.full_like(x, 0.6)
    item = dict(
        case=1,
        sharp=torch.ones(3, 4, 4),
        valid=torch.ones(1, 4, 4),
        tile_ok=torch.ones(4, 4, dtype=torch.bool),
    )
    # L1 = .8 - .4 alpha on [0,1], so the constrained minimizer is alpha=1.
    rows = fit_trust(post, [(x, denoised, item)])
    assert rows[0]["gradient"] == pytest.approx(-0.4)
    assert float(post.trust) == 1.0
    assert rows[-1]["loss"] == pytest.approx(0.4)
    assert torch.equal(old, post.refiner.weight) and post.refiner.weight.grad is None
    assert not any(p.requires_grad for p in post.parameters())


def test_summary_is_paired_by_case():
    rows = [
        dict(case=1, arm="full", psnr=20, l1=0.1),
        dict(case=2, arm="full", psnr=30, l1=0.2),
        dict(case=2, arm="off", psnr=29, l1=0.3),
        dict(case=1, arm="off", psnr=23, l1=0.05),
    ]
    result = paired_summary(rows)["off"]
    assert result["mean_delta"] == result["median_delta"] == 1
    assert result["improved"] == 1 and result["n"] == 2
    assert result["mean_l1_delta"] == pytest.approx(0.025)
