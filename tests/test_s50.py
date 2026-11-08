"""Geometry and trainability gates for partial backbone adaptation."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from s47_joint_native import coarse_sets
from s50_joint_finetune import configure_backbone, grid_sets, tunable
from s50_real_development import calibration_scenes


def test_grid_preserves_legacy_and_rectangular_units():
    h = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    h[:, 0, 2] = torch.tensor([1.0, 2.0, 3.0])
    h.requires_grad_()
    assert torch.equal(grid_sets(h, (384, 384), (12, 12)), coarse_sets(h))
    result = grid_sets(h, (1000, 760), (32, 24))
    torch.testing.assert_close(
        result[..., 0], torch.tensor([1.0, 2.0, 3.0], dtype=h.dtype).expand(768, 3)
    )
    result.sum().backward()
    assert torch.isfinite(h.grad).all()


def test_allowlist_and_buffers():
    model = torch.nn.Module()
    model.intro_gyro = torch.nn.Conv2d(2, 2, 1)
    model.image = torch.nn.Conv2d(2, 2, 1)
    model.bn = torch.nn.BatchNorm2d(2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    names = configure_backbone(model, True)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model.bn(model.image(model.intro_gyro(torch.ones(1, 2, 4, 4)))).sum().backward()
    opt.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and changed <= set(names)
    assert tunable("gyro_deblurring_blks.0.gyro_block.conv_deform.offset_conv.weight")
    assert not tunable("gyro_deblurring_blks.0.gyro_block.conv_deform.regular_conv.weight")
    assert configure_backbone(model, False) == []


def test_real_split_guard():
    import pytest

    split = dict(calibration=[str(i) for i in range(10)], monitor=["20"], sealed=["30"])
    assert len(calibration_scenes(split)) == 10
    split["sealed"].append("0")
    with pytest.raises(AssertionError):
        calibration_scenes(split)


def test_real_anchor_preserves_released_baseline(monkeypatch):
    import s50_joint_finetune as runner

    base = torch.randn(1, 16, 4, 4)
    published = base + 0.01

    def field(g, case, top, left, shape, pred):
        return base[0] + pred[0]

    monkeypatch.setattr(runner.kernel_set, "native_field", field)
    item = dict(
        case=None,
        geometry=None,
        box=(0, 0),
        y=torch.zeros(3, 8, 8),
        native_zero=base,
        native_anchor=published,
    )
    assert torch.equal(runner.native(item, torch.zeros(10)), published)
    pred = torch.ones(10, requires_grad=True)
    runner.native(item, pred).sum().backward()
    assert pred.grad[0] == base.numel()
