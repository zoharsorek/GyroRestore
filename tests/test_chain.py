"""019 §32 ChainModel: identity at init, the 1-stage pipeline vs restore_pnp, gradients, refiner."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from test_s30_table import _sigma_n, _toy  # noqa: E402

from gyrorestore.chain import ChainModel  # noqa: E402
from gyrorestore.drunet import GAMMA, GAMMA_EPS  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402

TINY = {
    "recipe": {"widths": (4, 4, 4, 4), "gyro_width": 8, "hidden": 8},
    "predictor": {"widths": (4, 4, 4, 4), "hidden": 8},
    "refiner": {**r27.ARCH1},
    "drunet": {"widths": (4, 8, 8, 8), "blocks": 2},
}


def _model(dru: torch.nn.Module) -> ChainModel:
    m = ChainModel.from_config(TINY)
    m.drunet = dru.requires_grad_(False)
    return m


def _quantiles(s0: torch.Tensor) -> torch.Tensor:
    """Every pixel of the z^(1/γ − 1) map: the exact σ_u."""
    return (s0.clamp(min=GAMMA_EPS).mean(0) ** (1 / GAMMA - 1)).flatten()


def test_zero_init_heads_are_the_identity():
    m = ChainModel.from_config(TINY)
    maps, sn = torch.rand(2, 9, 32, 32), torch.full((2,), 0.02)
    assert torch.equal(m.predict_recipe(maps, sn, torch.randn(2, 3, 64)), torch.zeros(2, 10))
    log_s, log_c = m.predict_params(maps, sn)
    assert torch.allclose(log_s.exp(), torch.full((2,), 49.0)) and torch.allclose(
        log_c, torch.zeros(2)
    )


def test_restore_matches_restore_pnp_node():
    y, op, support, dru = _toy(1)
    sn = _sigma_n(y, support)
    s0 = r27.e1_solve(y, op, support, dru)[2]
    m = _model(dru)
    for s, c in ((49, 1.0), (35, 0.35)):
        want = tab.node(y, op, support, dru, sn, s, c, s0)
        with torch.no_grad():
            z1, _ = m.restore(
                y,
                op,
                torch.from_numpy(support),
                torch.tensor(sn),
                torch.tensor(float(s)),
                torch.tensor(c),
                _quantiles(s0),
                300,
            )
        assert (z1 - want).abs().max() < 1e-6, (s, c)


def test_gradients_reach_sigma_and_c_but_not_drunet():
    y, op, support, dru = _toy(2)
    s0 = r27.e1_solve(y, op, support, dru)[2]
    m = _model(dru)
    sigma, c = torch.tensor(49.0, requires_grad=True), torch.tensor(0.6, requires_grad=True)
    z1, _ = m.restore(
        y, op, torch.from_numpy(support), torch.tensor(0.02), sigma, c, _quantiles(s0), 40
    )
    z1.mean().backward()
    for g in (sigma.grad, c.grad):
        assert g is not None and torch.isfinite(g) and g != 0
    assert all(p.grad is None for p in m.drunet.parameters())


def test_refine_is_the_r27_e1_refiner():
    torch.manual_seed(0)
    old = r27.Refiner1()
    for p in old.parameters():
        torch.nn.init.normal_(p, std=0.05)  # the zero-init outro would make any two heads equal
    m = ChainModel.from_config(TINY)
    m.refiner.load_state_dict(old.head.state_dict())
    b = {k: torch.rand(2, 3, 32, 32) for k in ("s1", "z1", "r1")}
    b |= {"light": torch.rand(2, 1, 32, 32).round(), "valid": torch.ones(2, 1, 32, 32)}
    with torch.no_grad():
        assert torch.equal(m.refine(b["s1"], b["z1"], b["r1"], b["light"], b["valid"]), old(b))


def test_drunet_stays_eval_in_train_mode():
    m = ChainModel.from_config(TINY).train()
    assert m.recipe.training and not m.drunet.training


# Implicit-vs-taped regimes: the first runs by default, the rest under `-m slow` (~4 s each on CPU).
# Keep the 64² toys; don't shrink them for speed. Support/edge effects break agreement at small
# sizes (pose rel Δ ≈ 1.0 at 24², 0.11 at 32²) and the float32 adjoint fails at 48², seed 7.
REGIMES = [
    (5, (35.0, 0.4)),
    pytest.param(6, (140.0, 0.05), marks=pytest.mark.slow),
    pytest.param(7, (255.0, 1.0), marks=pytest.mark.slow),
]


def _float64_problem(seed: int):
    y, op, support, _ = _toy(seed)
    op = MotionBlur(op.homographies.double(), op.weights.double(), tuple(y.shape[-2:]))
    mask = torch.from_numpy(support)[None].expand(3, -1, -1).double()
    return y.double(), op, mask


@pytest.mark.parametrize("seed, point", REGIMES)
def test_implicit_gradient_matches_a_taped_converged_solve(seed, point):
    """Auditor (i): implicit (adjoint at rtol 1e-5) vs autograd through a fixed-K solve converged
    to 1e-12, float64, on toy problems: rel Δ ≤ 1e-4 for dL/dc and dL/dσ."""
    from gyrorestore.chain import LAMBDA, ImplicitSolve, _normal
    from gyrorestore.solver import conjugate_gradient

    s0_, c0 = point
    y, op, mask = _float64_problem(seed)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    grads = []
    for taped in (False, True):
        sigma = torch.tensor(s0_, dtype=torch.float64, requires_grad=True)
        c = torch.tensor(c0, dtype=torch.float64, requires_grad=True)
        rho = LAMBDA * 0.02**2 / (sigma / 255) ** 2
        if taped:
            rhs = c * op.adjoint(y * mask) + rho * y
            apply = _normal(c, rho, op, mask)
            x = conjugate_gradient(apply, rhs, initial=y, steps=3000, rtol=1e-12, atol=0.0,
                                   check=False).image  # fmt: skip
        else:
            x = ImplicitSolve.apply(c, rho, y, mask, op, 300, {})
        (g * x).sum().backward()
        grads.append(torch.stack([sigma.grad, c.grad]))
    rel = ((grads[0] - grads[1]).abs() / grads[1].abs()).max()
    assert rel <= 1e-4, (seed, rel)


@pytest.mark.parametrize("seed, point", REGIMES)
def test_float32_implicit_gradient_converges_and_matches_float64(seed, point):
    """Auditor (float32 condition 3): at the production settings (GRAD_RTOL[float32]: refine 1e-6
    capped at 300, adjoint 3e-5 capped at ADJOINT_CAP) every float32 solve converges and dL/dc,
    dL/dσ are within 2e-3 relative of a float64 taped solve converged to 1e-12."""
    from gyrorestore.chain import LAMBDA, ImplicitSolve, _normal
    from gyrorestore.solver import conjugate_gradient

    s0_, c0 = point
    y, op, mask = _float64_problem(seed)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    op32 = MotionBlur(op.homographies.float(), op.weights.float(), tuple(y.shape[-2:]))
    grads, stats = [], {}
    for dt in (torch.float32, torch.float64):
        sigma = torch.tensor(s0_, dtype=dt, requires_grad=True)
        c = torch.tensor(c0, dtype=dt, requires_grad=True)
        rho = LAMBDA * 0.02**2 / (sigma / 255) ** 2
        if dt == torch.float32:
            x = ImplicitSolve.apply(c, rho, y.float(), mask.float(), op32, 300, stats)
        else:
            rhs = c * op.adjoint(y * mask) + rho * y
            x = conjugate_gradient(_normal(c, rho, op, mask), rhs, initial=y, steps=3000,
                                   rtol=1e-12, atol=0.0, check=False).image  # fmt: skip
        (g.to(dt) * x).sum().backward()
        grads.append(torch.stack([sigma.grad, c.grad]).double())
    assert stats["forward_converged"] and stats["refine_converged"], (seed, stats)
    assert stats["adjoint_converged"], (seed, stats)
    rel = ((grads[0] - grads[1]).abs() / grads[1].abs()).max()
    assert rel <= 2e-3, (seed, rel)


def test_implicit_path_records_cg_iterations_and_reaches_sigma_and_c():
    y, op, support, dru = _toy(5)
    s0 = r27.e1_solve(y, op, support, dru)[2]
    m = _model(dru)
    sigma, c = torch.tensor(35.0, requires_grad=True), torch.tensor(0.4, requires_grad=True)
    z1, _ = m.restore(y, op, torch.from_numpy(support), torch.tensor(0.02), sigma, c,
                      _quantiles(s0), 300)  # fmt: skip
    z1.sum().backward()
    keys = {"forward", "refine", "adjoint"}
    assert {f"{k}_{v}" for k in keys for v in ("iters", "converged")} <= set(m.cg_stats[0])
    assert torch.isfinite(sigma.grad) and torch.isfinite(c.grad) and c.grad != 0


@pytest.mark.slow  # one real crop, float64 FD through 5000-step solves: minutes on CPU
@pytest.mark.skipif(not tab.ROOT.exists(), reason="needs the S train data (SSD)")
def test_implicit_gradient_matches_float64_finite_difference_on_a_real_crop(capsys):
    """Auditor (ii): one real crop, float64 central differences on c and σ through the solve."""
    from gyrorestore import rsblur
    from gyrorestore.chain import LAMBDA, ImplicitSolve
    from gyrorestore.solver import conjugate_gradient

    starts, st = tab.stream(tab.ROOT)
    dru = tab.drunet_on(torch.device("cpu"))
    case = tab.table_ids("train")[0]
    yc, cop, cs, _, sigma_n, _, _ = tab.crop_case(
        case, 0, dru, starts, st, rsblur.matrices(), "cpu"
    )
    op = MotionBlur(cop.homographies.double(), cop.weights.double(), tuple(yc.shape[-2:]))
    y = yc.double()
    mask = torch.from_numpy(cs)[None].expand(3, -1, -1).double()
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(4), dtype=torch.float64)

    def rho_of(sigma):
        return LAMBDA * max(sigma_n, 0.001) ** 2 / (sigma / 255) ** 2

    def exact(c, sigma):
        rho = rho_of(sigma)
        rhs = c * op.adjoint(y * mask) + rho * y
        apply = lambda x: c * op.adjoint(op.forward(x) * mask) + rho * x  # noqa: E731
        x = conjugate_gradient(apply, rhs, initial=y, steps=5000, rtol=1e-13, atol=0.0).image
        return float((g * x).sum())

    report = {}
    for s0_, c0 in ((35.0, 0.35), (100.0, 0.05)):
        sigma = torch.tensor(s0_, dtype=torch.float64, requires_grad=True)
        c = torch.tensor(c0, dtype=torch.float64, requires_grad=True)
        x = ImplicitSolve.apply(c, rho_of(sigma), y, mask, op, 300, {})
        (g * x).sum().backward()
        hc, hs = 1e-4 * c0, 1e-4 * s0_
        fd_c = (exact(c0 + hc, s0_) - exact(c0 - hc, s0_)) / (2 * hc)
        fd_s = (exact(c0, s0_ + hs) - exact(c0, s0_ - hs)) / (2 * hs)
        rel = (abs(float(c.grad) - fd_c) / abs(fd_c), abs(float(sigma.grad) - fd_s) / abs(fd_s))
        report[f"sigma{s0_:.0f}_c{c0}"] = {"rel_dc": rel[0], "rel_dsigma": rel[1]}
        assert max(rel) <= 1e-3, report
    with capsys.disabled():
        print("FD_REPORT", case, report)


def test_shown_is_r27_bit_for_bit_with_finite_gradients_at_zero():
    t = torch.tensor([-0.5, 0.0, 1e-30, 0.3, 1.0, 2.0], requires_grad=True)
    from gyrorestore.chain import shown

    assert torch.equal(shown(t), r27.shown(t.detach()))
    shown(t).sum().backward()
    assert torch.isfinite(t.grad).all() and t.grad[1] == 0


def test_restore_batch_and_backward_leave_no_cached_stencils():
    y, op, support, dru = _toy(5)
    s0 = r27.e1_solve(y, op, support, dru)[2]
    m = _model(dru)
    log_s = torch.tensor([3.5], requires_grad=True)
    log_c = torch.tensor([-1.0], requires_grad=True)
    sup, q = torch.from_numpy(support)[None], _quantiles(s0)[None]
    z1, s1, _ = m.restore_batch(y[None], [op], sup, torch.tensor([0.02]), log_s, log_c, q, 300)
    assert op._cache is None
    (z1.sum() + s1.sum()).backward()
    assert op._cache is None and torch.isfinite(log_c.grad).all()


def _implicit_grads(seed: int, s0_: float, c0: float, retain: bool = False):
    from gyrorestore.chain import LAMBDA, ImplicitSolve

    y, op, support, _ = _toy(seed)
    mask = torch.from_numpy(support)[None].expand(3, -1, -1).float()
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed))
    sigma = torch.tensor(s0_, requires_grad=True)
    c = torch.tensor(c0, requires_grad=True)
    rho = LAMBDA * 0.02**2 / (sigma / 255) ** 2
    loss = (g * ImplicitSolve.apply(c, rho, y, mask, op, 300, {})).sum()
    loss.backward(retain_graph=retain)
    first = torch.stack([sigma.grad.clone(), c.grad.clone()])
    if retain:  # a second backward on the same graph: the dropped cache is rebuilt
        loss.backward()
        return first, torch.stack([sigma.grad, c.grad]) - first, op
    return first, None, op


def test_implicit_pair_savings_are_bit_exact(monkeypatch):
    """019 §32 item 3: saved rhs + the forward's residual as the refine's start ≡ recomputing."""
    from test_solver import reference_cg

    import gyrorestore.chain as chain

    for seed, point in ((5, (35.0, 0.4)), (7, (255.0, 1.0))):
        new, _, _ = _implicit_grads(seed, *point)
        monkeypatch.setattr(chain, "conjugate_gradient", reference_cg)
        old, _, _ = _implicit_grads(seed, *point)
        monkeypatch.undo()
        assert torch.equal(new, old), (seed, new, old)


def test_second_backward_rebuilds_the_dropped_cache():
    first, second, op = _implicit_grads(5, 35.0, 0.4, retain=True)
    assert torch.equal(first, second) and op._cache is None


def test_pose_gradient_loop_equals_one_shot_autograd():
    """Auditor condition 8: the per-pose loop's gradient ≡ one autograd pass (≤ 1e-10, float64)."""
    from gyrorestore.chain import pose_gradient

    y, op, mask = _float64_problem(5)
    g = torch.Generator().manual_seed(1)
    image, target = (torch.randn(y.shape, generator=g, dtype=torch.float64) for _ in range(2))
    looped = pose_gradient(op, image, target)
    poses = op.homographies.clone().requires_grad_(True)
    live = MotionBlur(poses, op.weights, op.shape, mask=op.mask)
    (shot,) = torch.autograd.grad((live.forward(image) * target).sum(), poses)
    assert ((looped - shot).abs().max() / shot.abs().max()).item() <= 1e-10


@pytest.mark.slow  # autograd through ~3000 float64 CG steps with live poses: ~40 s per seed
def test_implicit_pose_gradient_matches_a_taped_converged_solve():
    """019 §32 fully joint step 2: dL/dθ from the implicit solve vs autograd through a fixed-K
    solve converged to 1e-12 with differentiable poses (float64 toys; M fixed)."""
    from gyrorestore.chain import LAMBDA, ImplicitSolve, _normal
    from gyrorestore.solver import conjugate_gradient

    for seed, (s0_, c0) in ((5, (35.0, 0.4)), (6, (140.0, 0.05))):
        y, op, mask = _float64_problem(seed)
        g = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        c = torch.tensor(c0, dtype=torch.float64)
        rho = LAMBDA * 0.02**2 / (torch.tensor(s0_, dtype=torch.float64) / 255) ** 2
        poses = op.homographies.clone().requires_grad_(True)
        fixed = MotionBlur(poses.detach(), op.weights, op.shape, mask=op.mask)
        (g * ImplicitSolve.apply(c, rho, y, mask, fixed, 300, {}, poses)).sum().backward()
        implicit = poses.grad
        taped_poses = op.homographies.clone().requires_grad_(True)
        live = MotionBlur(taped_poses, op.weights, op.shape, mask=op.mask)
        rhs = c * live.adjoint(y * mask) + rho * y
        x = conjugate_gradient(_normal(c, rho, live, mask), rhs, initial=y, steps=3000,
                               rtol=1e-12, atol=0.0, check=False).image  # fmt: skip
        (taped,) = torch.autograd.grad((g * x).sum(), taped_poses)
        rel = ((implicit - taped).abs().max() / taped.abs().max()).item()
        assert rel <= 1e-4, (seed, rel)
