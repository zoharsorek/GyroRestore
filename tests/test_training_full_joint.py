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
from gyrorestore.operator import MotionBlur, valid_mask  # noqa: E402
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


def _synthetic_batch(n: int = 2, size: int = 32, count: int = 5) -> ChainBatch:
    """Tiny fully joint batch: a synthetic gyro window and Geometry (no SSD), crop at the frame
    centre, P = `count` poses, y = H sharp."""
    from test_training_chain_module import batch as stand_in

    from gyrorestore.benchmark import K

    gen = torch.Generator().manual_seed(4)
    f64 = dict(dtype=torch.float64)
    dt = 1 / 210
    geometry = [
        hprime.Geometry(
            times=torch.arange(-20, 31, **f64) * dt,
            rates=0.05 * torch.randn(51, 3, generator=gen, **f64),
            frame=torch.arange(11, **f64) * dt,
            white=torch.zeros(11, 3, **f64),
            noise=torch.zeros(11, 3, **f64),
            t_d=torch.tensor(0.0, **f64),
            bias=torch.zeros(3, **f64),
            ois=torch.tensor(1.0, **f64),
            pivot=torch.zeros(2, **f64),
            focal=torch.tensor(1.0, **f64),
            dr=torch.zeros(3, **f64),
            k=torch.as_tensor(K, **f64),
            box=((720 - size) // 2, (1280 - size) // 2),
            count=count,
        )  # fmt: skip
        for _ in range(n)
    ]
    poses = [tuple(t.float() for t in hprime.poses(g)) for g in geometry]
    base = stand_in(n)
    ops = [MotionBlur(h, w, (size, size)) for h, w in poses]
    y = torch.stack([o.forward(x) for o, x in zip(ops, base.sharp, strict=True)]).clamp(0, 1)
    return ChainBatch(
        inputs_h=base.inputs_h, sigma_n=base.sigma_n, gyro=base.gyro, recipe=base.recipe,
        table_l1=base.table_l1, y=y, sharp=base.sharp, support=base.support, light=base.light,
        valid=base.valid, ops=ops, poses=poses, geometry=geometry, sigma_u_q=base.sigma_u_q,
    )  # fmt: skip


def test_the_image_loss_reaches_every_head_on_a_synthetic_batch():
    """Auditor (fast reach, before the full run): with recipe_mse and table_l1 at 0, image_l1
    alone gives finite non-zero grads on RecipeNet, the predictor and the refiner, none on DRUNet;
    RecipeNet's still non-zero with its input to the predictor detached (the live-H′ pose path);
    r1's pose gradient is cut (decision b): dr1/drecipe flows only through s1."""
    batch = _synthetic_batch()
    m = _module("full_joint")
    m.loss_fns["chain"].weights.update({"recipe_mse": 0.0, "table_l1": 0.0})
    m.training_step(batch, 0).backward()
    for head in ("recipe", "predictor", "refiner"):
        grads = [p.grad for p in getattr(m.model, head).parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads), head
        assert any(g.abs().sum() > 0 for g in grads), head
    assert all(p.grad is None for p in m.model.drunet.parameters())

    m.zero_grad()
    predict = m.model.predict_params
    m.model.predict_params = lambda h, s, recipe: predict(h, s, recipe.detach())
    m.training_step(batch, 0).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.model.recipe.parameters())

    seen = {}
    refine = m.model.refine
    m.model.refine = lambda s1, z1, r1, light, valid: (
        seen.update(s1=s1, r1=r1) or refine(s1, z1, r1, light, valid)
    )
    with torch.enable_grad():
        out = m.outputs(batch)
    g = torch.randn_like(seen["r1"])
    (total,) = torch.autograd.grad((seen["r1"] * g).sum(), out["recipe"], retain_graph=True)
    via_s1 = []  # r1 = HᵀH s1 − Hᵀy on H′'s detached poses: d/ds1 is HᵀH g (self-adjoint)
    for i, geo in enumerate(batch.geometry):
        h, w = (t.float() for t in hprime.poses(geo, out["recipe"][i].detach()))
        op = MotionBlur(h, w, tuple(g.shape[-2:]), mask=valid_mask(h, w, tuple(g.shape[-2:])))
        via_s1.append(op.adjoint(op.forward(g[i])))
    (through,) = torch.autograd.grad(seen["s1"], out["recipe"], torch.stack(via_s1))
    assert total.abs().sum() > 0 and torch.allclose(total, through, rtol=1e-5, atol=1e-12)


def test_tile_mask_narrows_the_loss_but_not_the_loss_area():
    """Auditor (tile mask, 1 Nov): loss_mask = inner ∧ support ∧ tile_ok; loss_area (flag/abort)
    is measured before the tile mask; tile_masked_share is its own monitor."""
    batch = _synthetic_batch()
    batch.tile_ok = torch.ones(len(batch), 32, 32, dtype=torch.bool)
    batch.tile_ok[0, :16] = False  # half of sample 0 is masked
    m = _module("full_joint")
    m.inner = 32
    with torch.no_grad():
        out = m.outputs(batch)
    assert torch.equal(out["loss_mask"], out["area_mask"] & batch.tile_ok[:, None])
    m._collect("train", out, batch)
    rec = m.monitor["train"]
    area = out["area_mask"][:, 0].flatten(1).float().sum(1) / 32**2
    assert rec["loss_area"] == pytest.approx(area.tolist())
    assert rec["tile_masked"][1] == 0 and rec["tile_masked"][0] > 0.3
    log_s, log_c = out["params_h"]  # predictor monitors: σ, its well-set c·σ² direction, edges
    assert rec["log_sigma"] == pytest.approx(log_s.tolist())
    assert rec["log_c_sigma2"] == pytest.approx((log_c + 2 * log_s).tolist())
    assert rec["sigma_edge"] == [0.0, 0.0]  # the init σ is far from 10 and the cap
