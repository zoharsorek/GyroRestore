"""Coverage of complete-draw schedules and stage-specific parameter isolation."""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from s54_staged_chain import complete_order, configure, label_loss, update
from s54_summarize import paired


def test_complete_passes_include_every_draw_reproducibly():
    order = complete_order(11, 3, 54)
    assert order == complete_order(11, 3, 54)
    assert order != complete_order(11, 3, 55)
    assert all(sorted(order[i : i + 11]) == list(range(11)) for i in range(0, 33, 11))


def test_stages_update_only_intended_parameters_and_keep_uncertainty_frozen():
    model = nn.Module()
    model.recipe = nn.Linear(1, 1)
    model.recipe.scale = nn.Linear(1, 1)
    model.pma = nn.Linear(1, 1)
    model.restorer = nn.Linear(1, 1)
    model.post = nn.Module()
    model.post.refiner = nn.Linear(1, 1)
    model.post.denoiser = nn.Linear(1, 1)
    model.post.trust = nn.Parameter(torch.zeros(()))
    spec = dict(
        recipe=dict(lr=1e-4),
        pma=dict(lr=1e-4),
        motion=dict(recipe_lr=1e-5, pma_lr=3e-5),
        post=dict(refiner_lr=1e-4, trust_lr=1e-2),
    )
    prefixes = dict(
        recipe=("recipe.",),
        pma=("pma.",),
        motion=("recipe.", "pma."),
        post=("post.refiner.", "post.trust"),
    )
    for stage in spec:
        before = {k: v.clone() for k, v in model.state_dict().items()}
        opt = configure(model, stage, spec)
        expected = {
            k
            for k, _ in model.named_parameters()
            if k.startswith(prefixes[stage]) and not k.startswith("recipe.scale.")
        }
        actual = {k for k, p in model.named_parameters() if p.requires_grad}
        assert actual == expected
        if stage == "post":
            assert {g["name"]: g["lr"] for g in opt.param_groups} == dict(refiner=1e-4, trust=1e-2)
        opt.zero_grad(set_to_none=True)
        loss = sum(p.sum() for p in model.parameters() if p.requires_grad)
        update(loss, opt, 1.0)
        changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
        assert changed == expected
        assert not model.restorer.training


def test_calibration_uses_only_active_normalized_labels():
    pred = torch.arange(10.0, requires_grad=True)
    loss = label_loss(pred, dict(recipe=torch.zeros(10)))
    # Active positions 0,1,2,3,7,8,9; sum of squares =208.
    torch.testing.assert_close(loss, torch.tensor(208 / 7))
    loss.backward()
    torch.testing.assert_close(pred.grad[4:7], torch.zeros(3))


def test_summary_rejects_missing_cases_and_pairs_by_identity():
    base = [dict(case=1, psnr=20, l1=0.2), dict(case=2, psnr=30, l1=0.1)]
    new = [dict(case=2, psnr=29, l1=0.12), dict(case=1, psnr=23, l1=0.1)]
    result = paired(new, base)
    assert result["mean_delta"] == result["median_delta"] == 1
    assert result["improved"] == 1 and result["n"] == 2
    assert result["mean_l1_delta"] == pytest.approx(-0.04)
    with pytest.raises(AssertionError):
        paired(new[:1], base)
    with pytest.raises(AssertionError):
        paired([new[0], new[0]], base)
