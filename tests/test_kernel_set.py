"""019 §33 kernel set, its encoder and the GyroDeblurNet add-on (auditor's pre-smoke list)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from gyrorestore import gyrodeblur, hprime, kernel_set
from gyrorestore.benchmark import K
from gyrorestore.recipe_head import SD, RecipeHead
from gyrorestore.training.configs.s33 import kset
from gyrorestore.training.datasets.frames import PatchSampler

DT = 4.7577e-3  # S-train gyro interval (s), measured 2 Nov
GDN = Path.home() / "thesis/weights/gdn_synth_epoch300.pt"


def knot_times(span: tuple[int, int] = (-10, 20), per: int = 2) -> torch.Tensor:
    n = (span[1] - span[0]) * per + 1
    return torch.linspace(span[0] * DT, span[1] * DT, n, dtype=torch.float64)


def geometry(seed: int = 0) -> hprime.Geometry:
    g = torch.Generator().manual_seed(seed)
    times = torch.arange(-20, 31, dtype=torch.float64) * DT
    f64 = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    return hprime.Geometry(
        times=times, rates=f64(51, 3) * 0.3, frame=times[20:31], white=f64(11, 3) * 1e-3,
        noise=f64(11, 3) * 1e-3, t_d=torch.tensor(3e-3, dtype=torch.float64),
        bias=f64(3) * 1e-2, ois=torch.tensor(1.0, dtype=torch.float64),
        pivot=f64(2), focal=torch.tensor(1.0, dtype=torch.float64), dr=f64(3) * 1e-3,
        k=torch.tensor(K, dtype=torch.float64), box=(168, 448), count=81,
    )  # fmt: skip


def test_mass_sums_to_one_at_the_cap_and_is_the_indicator_as_s_vanishes():
    t = knot_times()
    t0, t1 = torch.tensor(0.0, dtype=t.dtype), torch.tensor(10 * DT, dtype=t.dtype)
    m = kernel_set.mass(t, t0, t1, torch.tensor(kernel_set.S_MAX * SD[0], dtype=t.dtype))
    assert 0.995 <= float(m.sum()) <= 1.005
    m0 = kernel_set.mass(t, t0, t1, torch.tensor(1e-9, dtype=t.dtype))
    inside = (t > t0) & (t < t1)
    assert torch.allclose(m0[inside] > 0, torch.ones_like(m0[inside], dtype=torch.bool))
    assert float(m0[(t < t0 - 1e-6) | (t > t1 + 1e-6)].abs().max()) == 0.0
    assert abs(float(m0.sum()) - 1) < 1e-9


def test_the_extension_and_the_gyro_window_cover_the_capped_uncertainty():
    s_max = kernel_set.S_MAX * SD[0]  # 15.5 ms
    assert kernel_set.EXT * DT >= 3 * s_max
    margin = 20 * DT  # hprime.WINDOW (20, 31) around 11 samples: 20 each side
    assert 3 * SD[0] + kernel_set.EXT * DT <= margin  # |t̂_d| ≤ 3 SD (RecipeHead BOUND)


def test_scale_starts_at_one_sd_and_stays_inside_its_bounds():
    s = kernel_set.scale_from(torch.tensor([0.0, -50.0, 50.0]))
    assert abs(float(s[0]) - 1) < 1e-6
    assert kernel_set.S_MIN * (1 - 1e-6) <= float(s.min()) <= float(s.max()) <= kernel_set.S_MAX


def test_flat_scores_pool_to_the_mass_weighted_mean():
    torch.manual_seed(0)
    enc = kernel_set.KernelSetEncoder(dim=8, heads=2, seeds=1)
    attn = enc.pma.attn
    with torch.no_grad():
        attn.in_proj_weight[:16].zero_()  # q and k: every score 0
        attn.in_proj_bias[:16].zero_()
    x = torch.randn(3, 5, 8)
    m = torch.rand(3, 5)
    m = m / m.sum(1, keepdim=True)
    bias = m.log()[:, None, None].expand(3, 2, 1, 5).reshape(6, 1, 5)
    seed = enc.pma.seed.expand(3, -1, -1)
    out = attn(seed, x, x, attn_mask=bias, need_weights=False)[0]
    v = x @ attn.in_proj_weight[16:].T + attn.in_proj_bias[16:]
    want = attn.out_proj((m[..., None] * v).sum(1, keepdim=True))
    torch.testing.assert_close(out, want)


def test_the_trajectory_keeps_hprime_inside_the_exposure_and_carries_the_graph():
    g = geometry()
    pred = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    s = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    h, t, m = kernel_set.trajectory(g, pred, s)
    core = hprime.knots(g.frame, hprime.model_rates(g, hprime.correction(pred)))
    first = kernel_set.EXT * 8 // kernel_set.STRIDE
    want = kernel_set.crop_homographies(g, core[:: kernel_set.STRIDE], hprime.correction(pred))
    torch.testing.assert_close(h[first : first + len(want)], want)
    assert abs(float(t[first])) < 1e-12 and abs(float(t[first + len(want) - 1]) - 1) < 1e-12
    assert 0.995 <= float(m.detach().sum()) <= 1.005
    (h.sum() + m.sum()).backward()
    assert pred.grad is not None and float(pred.grad.abs().sum()) > 0
    assert s.grad is not None and float(s.grad.abs()) > 0


def test_the_crop_homographies_copy_matches_hprime_poses():
    g = geometry(1)
    pred = torch.randn(10, dtype=torch.float64)
    corr = hprime.correction(pred)
    rot = hprime.slerp(hprime.knots(g.frame, hprime.model_rates(g, corr)), g.count)
    torch.testing.assert_close(kernel_set.crop_homographies(g, rot, corr), hprime.poses(g, pred)[0])


def test_cell_sets_are_displacements_on_the_cell_grid():
    h = torch.eye(3, dtype=torch.float64).expand(4, 3, 3).clone()
    h[:, 0, 2] = torch.arange(4.0)  # shift x by 0..3 px
    d = kernel_set.cell_sets(h, (32, 48))
    assert d.shape == (24, 4, 2)  # 4 × 6 cells
    torch.testing.assert_close(d[..., 0], torch.arange(4.0, dtype=torch.float64).expand(24, 4))
    assert float(d[..., 1].abs().max()) == 0.0


def addon(frozen: bool = True) -> kernel_set.KernelSetRestorer:
    torch.manual_seed(0)
    return kernel_set.KernelSetRestorer(gyrodeblur.network(), frozen=frozen)


def test_step_zero_add_on_is_the_backbone_bit_for_bit():
    r = addon().train()
    y, field = torch.rand(1, 3, 32, 32), torch.randn(1, 16, 16, 16)
    tokens = torch.randn(1, 64, 4, 4)
    torch.manual_seed(0)
    bare = gyrodeblur.network().eval()  # the same seeded init, without the hooks
    with torch.no_grad():
        assert torch.equal(r(y, field, tokens), bare(y, field, field, 100))
    assert not any(p.requires_grad for p in r.backbone.parameters())
    assert not r.backbone.training
    assert all(p.requires_grad for p in r.delta.parameters())


@pytest.mark.skipif(not GDN.exists(), reason="published GyroDeblurNet weights not on this machine")
def test_step_zero_add_on_is_published_gyrodeblurnet_in_fp32():
    published = gyrodeblur.load_network(GDN)
    r = kernel_set.KernelSetRestorer(gyrodeblur.load_network(GDN), frozen=True)
    y, field = torch.rand(1, 3, 32, 32), torch.randn(1, 16, 16, 16)
    with torch.no_grad():
        out = r(y, field, torch.randn(1, 64, 4, 4))
        assert torch.equal(out, published(y, field, field, 100))


def test_kam_is_the_identity_at_init():
    kam = kernel_set.KAM(8, 4)
    x = torch.randn(2, 8, 6, 6)
    assert torch.equal(kam(x, torch.randn(2, 4, 3, 3)), x)


def test_recipe_head_without_uncertainty_is_unchanged_and_the_scale_starts_at_zero():
    torch.manual_seed(0)
    a = RecipeHead()
    torch.manual_seed(0)
    b = kernel_set.UncertainRecipeHead()
    inputs, sigma, gyro = torch.rand(2, 9, 16, 16), torch.rand(2), torch.randn(2, 3, 64)
    pa = a(inputs, sigma, gyro)
    pb, raw = b.with_scale(inputs, sigma, gyro)
    assert torch.equal(pa, pb)
    assert float(raw.detach().abs().max()) == 0.0


def test_the_curriculum_ramps_alpha_to_one_and_stays():
    s = PatchSampler(n=8, batch=2, steps=4, per_frame=1, ramp=6)
    alphas = []
    for epoch in range(3):
        s.set_epoch(epoch)
        alphas += [b[0][2] for b in s]
    assert alphas[0] == 0.0 and alphas[-1] == 1.0
    assert all(a <= b for a, b in zip(alphas, alphas[1:], strict=False))
    assert math.isclose(alphas[3], 0.5)


def test_the_nll_never_enters_the_aux_calibration():
    for cfg in (kset.arm_a(), kset.arm_b()):
        (aux,) = [c for c in cfg.callbacks if c["cls"].endswith("AuxWeightCalibration")]
        assert tuple(aux["params"]["terms"]) == ("recipe_mse",)
        assert cfg.loss.weights["td_nll"] == 0.0


def test_the_field_window_must_start_on_even_pixels():
    with pytest.raises(ValueError, match="even"):
        kernel_set.clean_field(geometry(), 1, 0, 32)


def test_the_encoder_and_add_on_run_on_a_non_square_frame():
    """Full-frame mode (auditor M1): tokens on an (H/8)×(W/8) grid, the add-on at full size."""
    torch.manual_seed(0)
    enc = kernel_set.KernelSetEncoder()
    d, t, m = torch.randn(1, 4 * 6, 7, 2), torch.rand(1, 7), torch.full((1, 7), 1 / 7)
    tokens = enc(d, t, m, (4, 6))
    assert tokens.shape == (1, 64, 4, 6)
    r = addon()
    out = r(torch.rand(1, 3, 32, 48), torch.randn(1, 16, 16, 24), tokens)
    assert out.shape == (1, 3, 32, 48)


@pytest.mark.slow
@pytest.mark.skipif(not GDN.exists(), reason="published GyroDeblurNet weights not on this machine")
def test_step_zero_add_on_is_published_gyrodeblurnet_on_the_full_frame():
    """Auditor M1(b): 720×1280 input, 90×160 token grid; step 0 equals load_network (minutes)."""
    published = gyrodeblur.load_network(GDN)
    r = kernel_set.KernelSetRestorer(gyrodeblur.load_network(GDN), frozen=True)
    y, field = torch.rand(1, 3, 720, 1280), torch.randn(1, 16, 360, 640)
    with torch.no_grad():
        out = r(y, field, torch.randn(1, 64, 90, 160))
        assert torch.equal(out, published(y, field, field, 100))


def test_lightning_advances_the_patch_sampler_epoch():
    """fabric _set_sampler_epoch reaches PatchSampler only through batch_sampler.sampler."""
    from lightning.fabric.utilities.data import _set_sampler_epoch
    from torch.utils.data import DataLoader

    s = PatchSampler(n=8, batch=2, steps=4, per_frame=1, ramp=6)
    _set_sampler_epoch(DataLoader(list(range(8)), batch_sampler=s), 3)
    assert s.epoch == 3


FRAMES = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s32-fast/frames")
GYRO = Path("/Volumes/PortableSSD/Zohar Research/repo-data/GyroBlur-Synth")


@pytest.mark.skipif(not FRAMES.exists(), reason="s32-fast frames not mounted")
def test_the_loader_valid_is_under_the_true_corrected_operator():
    """019 §33 (auditor): the loss mask's valid comes from hprime.poses(g, labels), not from the
    record's uncorrected H; on a k > 1 record the two differ."""
    from gyrorestore.operator import valid_mask
    from gyrorestore.training.configs.s32.e2e import VAL_MONITOR
    from gyrorestore.training.datasets.frames import WINDOW, FramePatches, crop_homographies

    val = FramePatches(str(FRAMES), "val", str(GYRO), cases=VAL_MONITOR)
    i = next(j for j, p in enumerate(val.paths) if int(val.record_at(p)["case"]) == 2058)
    item, row = val[i], val.record(i)
    h, w = hprime.poses(item["geometry"], item["recipe"].double())
    want = valid_mask(h.float(), w.float(), (WINDOW, WINDOW))
    assert torch.equal(item["valid"][0] > 0, want)
    top, left = (int(v) for v in item["box"])
    raw = valid_mask(crop_homographies(row["homographies"], left, top).float(),
                     row["weights"].float(), (WINDOW, WINDOW))  # fmt: skip
    assert not torch.equal(raw, want)


def test_arms_share_the_effective_batch_and_the_ramp_point():
    """Auditor Q2 (3 Nov): arm A is batch 4 × accumulate 2; its ramp, counted in micro-batches,
    ends at the same 40 % of training as arm B's, and its aux calibration sees as many samples."""
    from gyrorestore.training.configs.s33 import kset

    share = {}
    for name in ("arm_a", "arm_b"):
        cfg = getattr(kset, name)()
        s, acc = cfg.data.train.batch_sampler, cfg.training.accumulate_grad_batches
        assert s.batch * acc == 8
        share[name] = (s.ramp / (s.steps * cfg.training.max_epochs),
                       cfg.callbacks[0]["params"]["batches"] * s.batch)  # fmt: skip
    assert share["arm_a"] == share["arm_b"]


@pytest.mark.skipif(not (FRAMES.exists() and GDN.exists()), reason="frames or weights missing")
def test_step_zero_arm_b_model_is_published_gyrodeblurnet_on_a_real_window():
    """Auditor Q3 (3 Nov): the full arm B path (RecipeNet, scale, trajectory, cell sets, encoder,
    add-on, the loader's fair field), not the restorer alone, is GyroDeblurNet at step 0."""
    from gyrorestore.training.datasets.chain import collate
    from gyrorestore.training.datasets.frames import FramePatches
    from gyrorestore.training.lightning_modules.kset_module import KernelSetModel

    cfg = kset.arm_b().model
    cfg.gdn_checkpoint = str(GDN)
    model = KernelSetModel(cfg).eval()
    val = FramePatches(str(FRAMES), "val", str(GYRO), frames=1, field=True)
    b = collate([val[0]])
    published = gyrodeblur.load_network(GDN)
    with torch.no_grad():
        want = published(b.y, b.field, b.field, 100)
        out = model(b.y, b.field, b.geometry, b.inputs_h, b.sigma_n, b.gyro)["x_hat"]
        assert torch.equal(out, want)
        half = torch.full((1,), 0.5)  # the curriculum path too
        out = model(b.y, b.field, b.geometry, b.inputs_h, b.sigma_n, b.gyro, b.recipe, half)
        assert torch.equal(out["x_hat"], want)


@pytest.mark.skipif(not (FRAMES.exists() and GDN.exists()), reason="frames or weights missing")
def test_arm_c_starts_at_gyrodeblurnet_and_trains_recipenet_through_it():
    """019 §34 arm C: a zero RecipeNet's native field ≈ the B6-fair field, so step 0 is the
    published GyroDeblurNet; the image loss reaches RecipeNet (not the frozen network)."""
    from gyrorestore.training.datasets.chain import collate
    from gyrorestore.training.datasets.frames import FramePatches
    from gyrorestore.training.lightning_modules.kset_module import KernelSetModel

    cfg = kset.arm_c().model
    cfg.gdn_checkpoint = str(GDN)
    model = KernelSetModel(cfg).train()
    assert not model.backbone.training
    assert not any(p.requires_grad for p in model.backbone.parameters())
    b = collate([FramePatches(str(FRAMES), "val", str(GYRO), frames=1, field=True)[0]])
    out = model(b.y, None, b.geometry, b.inputs_h, b.sigma_n, b.gyro, case=b.case, box=b.box)
    with torch.no_grad():
        want = gyrodeblur.load_network(GDN)(b.y, b.field, b.field, 100)
    torch.testing.assert_close(out["x_hat"].detach(), want, atol=2e-3, rtol=0)
    (out["x_hat"] - b.sharp).abs().mean().backward()
    grads = [p.grad for p in model.recipe.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


@pytest.mark.skipif(not (FRAMES.exists() and GDN.exists()), reason="frames or weights missing")
def test_arm_d_starts_at_arm_c_and_trains_its_field_correction():
    """019 §34 arm D: ΔV is zero at init, so step 0 is arm C's (≈ GyroDeblurNet) exactly; the image
    loss reaches the ΔV head and RecipeNet; the frozen network stays untouched."""
    from gyrorestore.training.datasets.chain import collate
    from gyrorestore.training.datasets.frames import FramePatches
    from gyrorestore.training.lightning_modules.kset_module import KernelSetModel

    models = {}
    for arm in ("C", "D"):
        cfg = getattr(kset, f"arm_{arm.lower()}")().model
        cfg.gdn_checkpoint = str(GDN)
        models[arm] = KernelSetModel(cfg).train()
    b = collate([FramePatches(str(FRAMES), "val", str(GYRO), frames=1, field=True)[0]])
    args = (b.y, None, b.geometry, b.inputs_h, b.sigma_n, b.gyro)
    out = models["D"](*args, case=b.case, box=b.box)
    with torch.no_grad():
        want = models["C"](*args, case=b.case, box=b.box)["x_hat"]
    assert not out["dv"].abs().any()
    # 1.1e-6 measured: grad-mode vs no-grad CPU kernels
    torch.testing.assert_close(out["x_hat"].detach(), want, atol=1e-5, rtol=0)
    (out["x_hat"] - b.sharp).abs().mean().backward()
    assert models["D"].dv.weight.grad.abs().sum() > 0
    assert not any(p.requires_grad for p in models["D"].backbone.parameters())
