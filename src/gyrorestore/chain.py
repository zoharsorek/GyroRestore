"""019 §32 chain model: RecipeNet, (σ, c) predictor and e1 refiner around a frozen DRUNet."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gyrorestore.drunet import (
    COLOR_CHECKPOINT_SHA256,
    GAMMA,
    GAMMA_EPS,
    DRUNet,
    load_drunet,
    sigma_u_from_quantiles,
)
from gyrorestore.operator import MotionBlur
from gyrorestore.predictor import ParamPredictor
from gyrorestore.recipe_head import RecipeHead
from gyrorestore.refine import RefineHead
from gyrorestore.solver import conjugate_gradient

LAMBDA = 0.23  # DPIR's ρ = λ σ_n² / σ² (gyrorestore.pnp.schedule)
# backward CG rtols per dtype (019 §32, auditor-approved): float32 cannot reach float64's
GRAD_RTOL = {  # dtype -> {"refine": x* accuracy for the gradient terms, "adjoint": λ accuracy}
    torch.float64: {"refine": 1e-8, "adjoint": 1e-5},
    torch.float32: {"refine": 1e-6, "adjoint": 3e-5},
}
ADJOINT_CAP = 600  # adjoint CG iteration cap (the refine is capped at the forward's cap)
NOISE_MAP_RANGE = (0.5, 2.0)  # σ_u(x) / σ_u: the per-pixel factor's clamp (DRUNet's range)


@torch.no_grad()
def normal_diagonal(op: MotionBlur, support: Tensor, rows: int = 8192) -> tuple[Tensor, Tensor]:
    """d = diag(HᵀMH) and a = diag(HᵀM) per pixel, exactly: d_i = Σ_u M(u) H[u, i]² (each row's
    entries summed over the poses before squaring: poses that land on the same pixel, short
    trails) and a_i = M(i) H[i, i]; in chunks of `rows` observation pixels (019 §32).

    op: the operator (its poses, weights and shape).
    support: H×W data mask M.
    Returns: (d, a), each H×W.
    """
    h, w = op.shape
    n = h * w
    stencils = [
        (op._stencil(pose.detach())[:2], weight)
        for pose, weight in zip(op.homographies, op.weights, strict=True)
        if weight != 0
    ]
    m = support.flatten().to(op.weights.dtype)
    out = torch.zeros(n, dtype=op.weights.dtype, device=op.weights.device)
    own = torch.zeros_like(out)
    for r0 in range(0, n, rows):
        r1 = min(r0 + rows, n)
        if not m[r0:r1].any():
            continue
        cols = torch.cat([idx[:, r0:r1].flatten() for (idx, _), _ in stencils])
        vals = torch.cat([(coef[:, r0:r1] * wt).flatten() for (_, coef), wt in stencils])
        row = torch.arange(r0, r1, device=out.device).repeat(4 * len(stencils))
        keys, inverse = torch.unique(row * n + cols, return_inverse=True)
        sums = torch.zeros(len(keys), dtype=out.dtype, device=out.device).index_add_(
            0, inverse, vals
        )
        rows_, cols_ = keys // n, keys % n
        out.index_add_(0, cols_, sums.square() * m[rows_])
        diag = rows_ == cols_
        own.index_add_(0, cols_[diag], sums[diag] * m[rows_[diag]])
    return out.view(h, w), own.view(h, w)


def noise_factor(op: MotionBlur, support: Tensor, c: Tensor, rho: Tensor) -> Tensor:
    """The per-pixel σ_u factor from the spatially varying H (019 §32, user 30 Oct: exploit the
    spatially varying operator): the Jacobi estimate of the solve's noise variance,
    x_i ≈ (c (HᵀMy)_i + ρ y_i) / (c d_i + ρ), so for white noise
    var ∝ (c² d + 2cρ a + ρ²) / (c d + ρ)², d = diag(HᵀMH), a = diag(HᵀM) (normal_diagonal,
    exact; a is the covariance of y_i with the data term's own use of pixel i, auditor), as a
    standard-deviation ratio to its window mean, clamped to NOISE_MAP_RANGE. Uniform d and a give
    exactly 1. Differentiable in c and ρ (d, a are fixed).

    Returns: H×W factor.
    """
    d, a = normal_diagonal(op, support)
    var = (c**2 * d + 2 * c * rho * a + rho**2) / (c * d + rho) ** 2
    return (var / var.mean()).sqrt().clamp(*NOISE_MAP_RANGE)


def shown(t: Tensor) -> Tensor:
    """Display gamma of linear light clipped to [0, 1] (the refiner's image inputs).

    t: linear image.
    Returns: t clamped to [0, 1], to the power 1/2.2 (r27's values bit for bit).
    """
    x = t.clamp(0, 1)
    on = x > 0
    # x ** (1/2.2) has an infinite slope at 0, so a zero pixel made NaN gradients in the joint run
    return torch.where(on, x, 1.0) ** (1 / 2.2) * on


def _seeded(seed: int, cls: type[nn.Module], kwargs: Mapping[str, Any]) -> nn.Module:
    """cls(**kwargs) built from a fresh generator state `seed`, leaving the global RNG untouched.

    seed: torch.manual_seed value for the construction.
    cls: the head class.
    kwargs: its constructor arguments.
    Returns: the head.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return cls(**kwargs)


def _normal(c: Tensor, rho: Tensor, op: MotionBlur, mask: Tensor):
    def apply(x: Tensor) -> Tensor:
        return c * op.adjoint(op.forward(x) * mask) + rho * x

    return apply


def pose_gradient(op: MotionBlur, image: Tensor, target: Tensor) -> Tensor:
    """d/dθ ⟨H_θ image, target⟩ for every pose, one pose at a time (bounded memory: one pose's
    stencil graph alive; H_θ v = mask · Σ_p w_p S_p(θ_p) v, so pose p's gradient needs only S_p).

    op: the operator (its homographies, weights and mask; poses are re-stenciled with grad).
    image, target: C×H×W.
    Returns: P×3×3, the gradient w.r.t. op.homographies.
    """
    flat = image.flatten(1)
    weighted = (target * op.mask).flatten(1)
    out = torch.zeros_like(op.homographies)
    with torch.enable_grad():
        for p, (pose, weight) in enumerate(zip(op.homographies, op.weights, strict=True)):
            if weight == 0:
                continue
            pose = pose.detach().requires_grad_(True)
            indices, coefficients, _ = op._stencil(pose)
            value = weight * ((flat[:, indices] * coefficients).sum(1) * weighted).sum()
            (out[p],) = torch.autograd.grad(value, pose)
    return out


class ImplicitSolve(torch.autograd.Function):
    """x* = A⁻¹ b, A = c·HᵀMH + ρI, b = c·HᵀMy + ρy: restore_pnp's own converged solve forward
    (from y, rtol 1e-5, its true-residual restart), implicit gradients backward from one adjoint
    solve λ = A⁻¹ g (A symmetric): dL/dc = λᵀ HᵀM(y − H x*), dL/dρ = λᵀ(y − x*).
    The gradient terms difference y against H x*, so the backward evaluates them at x* refined
    to GRAD_RTOL[dtype]["refine"] (warm-started, capped at the forward's cap; the forward output
    stays the gates' solve): at rtol 1e-5 alone the gradient was off by ~1e-3 relative (29 Oct,
    float64 toy problems). Float32 cannot reach float64's rtols (019 §32 float32 disclosure), so
    GRAD_RTOL is per dtype; the adjoint is capped at ADJOINT_CAP. stats gets each solve's
    iterations and converged.
    poses (optional, P×3×3, may require grad): the homographies `op` was built from (detached);
    their gradient is dL/dθ = c[(∂H λ)ᵀM r − (Hλ)ᵀM ∂H x*], r = y − Hx* (019 §32 fully joint;
    M treated as fixed: piecewise constant), from one autograd pass per pose (pose_gradient)."""

    @staticmethod
    def forward(ctx: Any, c: Tensor, rho: Tensor, y: Tensor, mask: Tensor, op: MotionBlur,
                cap: int, stats: dict[str, int],
                poses: Tensor | None = None) -> Tensor:  # fmt: skip
        c0, r0 = c.detach(), rho.detach()
        rhs = c0 * op.adjoint(y * mask) + r0 * y
        solve = conjugate_gradient(_normal(c0, r0, op, mask), rhs, initial=y, steps=cap, rtol=1e-5)
        stats["forward_iters"], stats["forward_converged"] = solve.iterations, solve.converged
        # rhs and the forward's true residual at x* are exactly what the backward's refine would
        # recompute (bit for bit): kept to save 1.5 operator pairs per step
        ctx.save_for_backward(solve.image, y, mask, c0, r0, rhs, solve.residual)
        ctx.op, ctx.cap, ctx.stats = op, cap, stats
        return solve.image

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        x, y, mask, c, rho, rhs, residual = ctx.saved_tensors
        op = ctx.op
        with torch.no_grad():
            apply = _normal(c, rho, op, mask)
            rtol = GRAD_RTOL[x.dtype]
            ref = conjugate_gradient(apply, rhs, initial=x, steps=ctx.cap, rtol=rtol["refine"],
                                     initial_residual=residual)  # fmt: skip
            x = ref.image
            adj = conjugate_gradient(
                apply, grad.contiguous(), steps=ADJOINT_CAP, rtol=rtol["adjoint"]
            )
            lam = adj.image
            ctx.stats["refine_iters"], ctx.stats["refine_converged"] = ref.iterations, ref.converged
            ctx.stats["adjoint_iters"], ctx.stats["adjoint_converged"] = (
                adj.iterations,
                adj.converged,
            )
            residual = (y - op.forward(x)) * mask
            grad_c = (lam * op.adjoint(residual)).sum()
            grad_rho = (lam * (y - x)).sum()
            grad_poses = None
            if len(ctx.needs_input_grad) > 7 and ctx.needs_input_grad[7]:
                h_lam = op.forward(lam) * mask
                grad_poses = c * pose_gradient(
                    op, torch.cat((lam, x)), torch.cat((residual, -h_lam))
                )
            op.drop_cache()
        grads = (grad_c, grad_rho, None, None, None, None, None, grad_poses)
        return grads[: len(ctx.needs_input_grad)]  # called with or without poses


class ChainModel(nn.Module):
    """RecipeNet → H′; predictor → (σ, c); 1-stage pipeline with a frozen DRUNet; refiner on top."""

    def __init__(
        self,
        recipe: Mapping[str, Any],
        predictor: Mapping[str, Any],
        refiner: Mapping[str, Any],
        drunet: Mapping[str, Any],
        init_seed: int = 0,
        noise_map: bool = False,
        refiner_light: bool = True,
    ) -> None:
        """Build the heads and load the frozen denoiser.

        recipe: RecipeHead kwargs.
        predictor: ParamPredictor kwargs.
        refiner: RefineHead kwargs (the §27 e1 arch: 11 channels).
        drunet: {"checkpoint", "sha256"} for the colour checkpoint, or DRUNet kwargs (fixtures).
        init_seed: each head is initialised as `torch.manual_seed(init_seed); Head(...)`, the
            pre-§32 trainers' init, whichever other heads exist.
        noise_map: DRUNet's σ_u per pixel (σ_u · noise_factor from H) instead of one scalar.
        refiner_light: the light mask among the refiner's inputs (False: dropped, the light
            survey's pre-registered change, 019 §32; the refiner then takes 10 channels).
        """
        super().__init__()
        self.noise_map, self.refiner_light = noise_map, refiner_light
        self.recipe = _seeded(init_seed, RecipeHead, recipe)
        self.predictor = _seeded(init_seed, ParamPredictor, predictor)
        self.refiner = _seeded(init_seed, RefineHead, refiner)
        d = dict(drunet)
        if d.get("checkpoint"):
            sha = d.get("sha256") or COLOR_CHECKPOINT_SHA256
            self.drunet = load_drunet(d["checkpoint"], expected_sha256=sha, channels=3)
        else:
            self.drunet = DRUNet(channels=3, **d).eval().requires_grad_(False)
        self.cg_stats: list[dict[str, int]] = []  # per restore(): forward/adjoint CG iterations

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> ChainModel:
        """Build from config.model.

        cfg: mapping with recipe, predictor, refiner and drunet entries.
        Returns: the model.
        """
        heads = {k: dict(cfg[k]) for k in ("recipe", "predictor", "refiner", "drunet")}
        return cls(**heads, init_seed=int(cfg.get("init_seed", 0)),
                   noise_map=bool(cfg.get("noise_map", False)),
                   refiner_light=bool(cfg.get("refiner_light", True)))  # fmt: skip

    def train(self, mode: bool = True) -> ChainModel:
        super().train(mode)
        self.drunet.eval()
        return self

    def predict_recipe(self, inputs: Tensor, sigma_n: Tensor, gyro: Tensor) -> Tensor:
        """SD-normalised recipe corrections.

        inputs: B×9×h×w maps on H.
        sigma_n: B blind noise σ.
        gyro: B×3×64 recorded rates.
        Returns: B×10.
        """
        return self.recipe(inputs, sigma_n, gyro)

    def predict_params(
        self, inputs: Tensor, sigma_n: Tensor, recipe: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Per-image (log σ ×1/255, log c), inside the predictor's clamps.

        inputs: B×9×h×w maps.
        sigma_n: B blind noise σ.
        recipe: B×10 RecipeNet outputs (a predictor built with recipe_dim = 10), or None.
        Returns: (log σ, log c), each B.
        """
        if recipe is None:
            return self.predictor(inputs, sigma_n)
        return self.predictor(inputs, sigma_n, recipe)

    def restore(
        self,
        y: Tensor,
        op: MotionBlur,
        support: Tensor,
        sigma_n: Tensor,
        sigma255: Tensor,
        c: Tensor,
        sigma_u_q: Tensor,
        cg_steps: int,
        taped: bool = False,
        poses: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """The 1-stage pipeline on one crop, differentiable in σ and c.

        y: 3×S×S linear observation.
        op: the crop's MotionBlur.
        support: S×S bool data mask.
        sigma_n: blind noise σ (scalar tensor).
        sigma255: start σ, ×1/255 (scalar tensor).
        c: uniform data weight (scalar tensor).
        sigma_u_q: Q quantiles of the full frame's z^(1/γ − 1) at the 1-step early stop.
        cg_steps: CG iteration cap (restore_pnp's 300); the solve stops at rtol 1e-5 · ‖rhs‖.
        taped: tests only: autograd through exactly cg_steps iterations instead of implicit.
        poses: the homographies `op` was built from, carrying the graph to RecipeNet (fully joint):
        the implicit solve returns their gradient.
        Returns: (z1 the denoised output, s1 the CG solve), each 3×S×S.
        """
        mask = support[None].expand(3, -1, -1).to(y.dtype)
        rho = LAMBDA * sigma_n.clamp_min(0.001) ** 2 / (sigma255 / 255) ** 2
        if taped:

            def apply(x: Tensor) -> Tensor:
                return c * op.adjoint(op.forward(x) * mask) + rho * x

            rhs = c * op.adjoint(y * mask) + rho * y
            s1 = conjugate_gradient(apply, rhs, initial=y, steps=cg_steps, rtol=1e-5, check=False)
            s1 = s1.image
        else:
            stats: dict[str, int] = {}
            self.cg_stats.append(stats)
            s1 = ImplicitSolve.apply(c, rho, y, mask, op, cg_steps, stats, poses)
        sigma_u = sigma_u_from_quantiles(sigma_u_q, sigma255 / 255)
        if self.noise_map:
            sigma_u = sigma_u * noise_factor(op, support, c, rho)
        return self.denoise(s1[None], sigma_u)[0], s1

    def denoise(self, s1: Tensor, sigma_u: Tensor) -> Tensor:
        """DRUNet in display gamma at a scalar σ_u (r27.denoise_e1's ops).

        s1: N×3×H×W linear solve.
        sigma_u: scalar σ_u, or an H×W map (the noise map, the same for the N images).
        Returns: N×3×H×W linear output.
        """
        height, width = s1.shape[-2:]
        pad = (0, -width % 8, 0, -height % 8)
        u = F.pad(s1.clamp(min=GAMMA_EPS) ** (1 / GAMMA), pad, mode="replicate")
        if sigma_u.dim() == 2:
            s = F.pad(sigma_u.to(u)[None, None], pad, mode="replicate").expand(len(u), -1, -1, -1)
        else:
            s = sigma_u.to(u).reshape(1, 1, 1, 1).expand(len(u), 1, *u.shape[-2:])
        out = self.drunet(torch.cat((u, s), dim=1))
        return out[:, :, :height, :width].clamp(min=0) ** GAMMA

    def restore_batch(
        self,
        y: Tensor,
        ops: Sequence[MotionBlur],
        support: Tensor,
        sigma_n: Tensor,
        log_sigma: Tensor,
        log_c: Tensor,
        sigma_u_q: Tensor,
        cg_steps: int,
        poses: Sequence[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """restore() per sample (each crop has its own operator), plus r1 = Hᵀ(H s1 − y).

        y: B×3×S×S.
        ops: B operators.
        support: B×S×S bool.
        sigma_n: B.
        log_sigma: B, from predict_params.
        log_c: B; c is capped at 1, restore_pnp's data-weight range.
        sigma_u_q: B×Q.
        cg_steps: CG iteration cap.
        poses: per sample, the live homographies each op was built from (fully joint), or None.
        r1's value uses the live operator; its pose gradient is cut (019 §32 user choice (b)).
        Returns: (z1, s1, r1), each B×3×S×S.
        """
        z1, s1, r1 = [], [], []
        for i, op in enumerate(ops):
            z, s = self.restore(
                y[i],
                op,
                support[i],
                sigma_n[i],
                log_sigma[i].exp(),
                log_c[i].exp().clamp(max=1.0),
                sigma_u_q[i],
                cg_steps,
                poses=None if poses is None else poses[i],
            )
            z1.append(z)
            s1.append(s)
            r1.append(op.adjoint(op.forward(s) - y[i]))
            op.drop_cache()  # one cached crop operator at a time (rebuilt in backward)
        return torch.stack(z1), torch.stack(s1), torch.stack(r1)

    def refine(self, s1: Tensor, z1: Tensor, r1: Tensor, light: Tensor, valid: Tensor) -> Tensor:
        """z1 + the refiner's correction (r27 Refiner1, the §27 e1 arm).

        s1: B×3×S×S CG solve.
        z1: B×3×S×S 1-stage output.
        r1: B×3×S×S Hᵀ(H s1 − y).
        light: B×1×S×S light_y mask.
        valid: B×1×S×S operator valid mask.
        Returns: B×3×S×S.
        """
        parts = [shown(s1), shown(z1), r1, *([light] if self.refiner_light else []), valid]
        return z1 + self.refiner.correction(torch.cat(parts, 1))
