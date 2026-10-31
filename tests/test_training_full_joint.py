"""019 §32 fully joint mode: the regression anchor vs the joint mode, gradients reach every head,
the dataset's geometry checks, r1 on the live H′, and the leakage-free model inputs."""

from __future__ import annotations

import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_training_chain_module import config  # noqa: E402

from gyrorestore import hprime  # noqa: E402
from gyrorestore.operator import valid_mask  # noqa: E402
from gyrorestore.training.datasets.chain import ChainBatch, TableShards  # noqa: E402
from gyrorestore.training.lightning_modules.chain_module import ChainLightningModule  # noqa: E402

SMOKE = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s32-smoke/d")
GYRO = Path(__file__).parents[1] / "data/GyroBlur-Synth"
needs_data = pytest.mark.skipif(
    not (SMOKE / "train_000.pt").exists() or not (GYRO / "gyro_train.txt").exists(),
    reason="needs the §32 smoke records and the S gyro stream (SSD)",
)


@pytest.fixture(scope="module")
def batch() -> ChainBatch:
    ds = TableShards(str(SMOKE), "train", image=True, gyro_root=str(GYRO))
    return ds.collate_fn([ds[0], ds[1]]).to("cpu")


def _module(mode: str, freeze=("drunet",)) -> ChainLightningModule:
    cfg = config(mode, freeze)
    if mode == "full_joint":
        cfg.model.predictor = {**cfg.model.predictor, "recipe_dim": 10}
    torch.manual_seed(0)
    m = ChainLightningModule(cfg)
    m.log = lambda *a, **k: None
    return m


@pytest.mark.slow  # real §32 smoke records through full-size CG solves: ~70 s on CPU
@needs_data
def test_frozen_recipe_full_joint_equals_the_joint_mode(batch):
    """Auditor condition 1: with RecipeNet frozen, full_joint ≡ the joint mode fed the same live
    H′ (operator, support, valid) and the same maps: the loss and the refiner grads bit-equal, the
    predictor grads ≤ 1e-6 relative (one predictor call vs joint's two: float reordering)."""
    full = _module("full_joint", freeze=("drunet", "recipe"))
    joint = _module("joint", freeze=("drunet", "recipe"))
    for m in (full, joint):  # recipe_mse weight 0 (the anchor's setting): only full_joint has it
        m.loss_fns["chain"].weights["recipe_mse"] = 0.0
    shared = {
        k: v for k, v in full.state_dict().items() if not k.startswith("model.predictor.recipe")
    }
    joint.load_state_dict(shared)
    with torch.no_grad():
        recipe = full.model.predict_recipe(batch.inputs_h, batch.sigma_n, batch.gyro)
    poses = [hprime.poses(g, r) for g, r in zip(batch.geometry, recipe, strict=True)]
    poses = [(h.float(), w.float()) for h, w in poses]
    size = tuple(batch.y.shape[-2:])
    valid = torch.stack([valid_mask(h, w, size) for h, w in poses])
    as_joint = replace(batch, poses=poses, ops=None, inputs_hp=batch.inputs_h,
                       sigma_n_hp=batch.sigma_n,
                       support=valid & (batch.light[:, 0] == 0)).to("cpu")  # fmt: skip
    loss_full = full.training_step(batch, 0)
    loss_joint = joint.training_step(as_joint, 0)
    loss_full.backward()
    loss_joint.backward()
    assert torch.equal(loss_full, loss_joint)
    full_params = dict(full.named_parameters())
    for name, p in joint.named_parameters():
        if p.grad is None:
            continue
        other = full_params[name].grad
        if name.startswith("model.predictor."):
            # joint calls the predictor twice (anchor on H, image on H′ maps) and sums the two
            # gradients; full_joint calls it once for both terms: float reordering only
            assert ((p.grad - other).abs().max() / p.grad.abs().max().clamp_min(1e-30)) <= 1e-6
        else:
            assert torch.equal(p.grad, other), name


@pytest.mark.slow  # real §32 smoke records through full-size CG solves: ~35 s on CPU
@needs_data
def test_the_image_loss_reaches_every_head(batch):
    m = _module("full_joint")
    m.loss_fns["chain"].weights.update({"recipe_mse": 0.0, "table_l1": 0.0})  # image loss only
    m.training_step(batch, 0).backward()
    for head in ("recipe", "predictor", "refiner"):
        grads = [p.grad for p in getattr(m.model, head).parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), head
    assert all(p.grad is None for p in m.model.drunet.parameters())


@pytest.mark.slow  # real §32 smoke records through full-size CG solves: ~30 s on CPU
@needs_data
def test_r1_uses_the_live_operator(batch):
    """Auditor condition 5: r1's value moves with the recipe (only its pose gradient is cut)."""
    m = _module("full_joint")
    refined = []
    m.model.refine = lambda s1, z1, r1, light, valid: refined.append(r1) or z1
    with torch.no_grad():
        m.outputs(batch)
        m.model.recipe.out.bias += 0.5  # a different recipe → a different H′
        m.outputs(batch)
    assert not torch.equal(refined[0], refined[1])


@needs_data
def test_geometry_checks_reject_held_records():
    with pytest.raises(ValueError, match="train/val records only"):
        TableShards(str(SMOKE), "held", image=False, gyro_root=str(GYRO))


def test_model_inputs_never_read_the_truth():
    """Auditor (label leakage, extra): RecipeNet reads inputs_h, sigma_n and gyro (the observed,
    perturbed stream) and the predictor inputs_h, sigma_n and RecipeNet's output; the truth
    (recipe labels, geometry's true fields) feeds only losses, metrics and H′'s observed-input
    miscalibration."""
    import inspect

    from gyrorestore.training.lightning_modules import chain_module

    source = inspect.getsource(chain_module.ChainLightningModule._full_joint)
    assert "predict_recipe(batch.inputs_h, batch.sigma_n, batch.gyro)" in source
    assert "predict_params(batch.inputs_h, batch.sigma_n, recipe)" in source
    assert "batch.recipe" not in source and "batch.sharp" not in source
    assert {f.name for f in fields(ChainBatch)} >= {"inputs_h", "sigma_n", "gyro", "geometry"}


def test_more_than_one_percent_empty_support_aborts_the_epoch():
    m = _module("full_joint")
    m.empty_support = {"train": [1, 100]}
    m._check_empty_support("train")  # 1 % is allowed
    m.empty_support = {"train": [2, 100]}
    with pytest.raises(RuntimeError, match="2/100"):
        m._check_empty_support("train")
