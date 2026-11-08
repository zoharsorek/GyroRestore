"""Spatial exposure weights with an exact transpose and implicit solve derivatives.

Weights live at observation pixels: A x(p) = sum_j alpha_j(p) S_j x(p).
They are fixed inside each solve, so A remains linear in x. No vendor or pinned
legacy operator implementation is modified.
"""

import torch

from gyrorestore.chain import ADJOINT_CAP, GRAD_RTOL, NOISE_MAP_RANGE, _normal
from gyrorestore.operator import BLOCK_ENTRIES, MotionBlur
from gyrorestore.solver import conjugate_gradient


class SpatialMotionBlur(MotionBlur):
    """Frozen numerical operator; live poses/weights enter SpatialSolve explicitly."""

    def __init__(self, homographies, masses, alpha, shape, **kwargs):
        if alpha.shape != (len(masses), *shape):
            raise ValueError("alpha must be poses x height x width")
        if alpha.dtype != masses.dtype or alpha.device != masses.device:
            raise ValueError("alpha must match pose/mass dtype and device")
        if (
            not alpha.isfinite().all()
            or (alpha < 0).any()
            or not torch.allclose(alpha.sum(0), torch.ones_like(alpha[0]))
        ):
            raise ValueError("alpha must be nonnegative and sum to one at every pixel")
        if torch.count_nonzero(alpha[masses == 0]):
            raise ValueError("zero-mass poses must remain zero")
        super().__init__(homographies.detach(), masses.detach(), shape, **kwargs)
        self.alpha = alpha.detach()

    def _cached(self):
        pixels = self._pixels.shape[1]
        if self._cache is None and 4 * len(self.weights) * pixels <= self.cache_entries:
            count = max(1, BLOCK_ENTRIES // (4 * pixels))
            self._cache = []
            for k in range(0, len(self.weights), count):
                stencils = [self._stencil(p)[:2] for p in self.homographies[k : k + count]]
                indices = torch.cat([i for i, _ in stencils])
                folded = torch.cat(
                    [
                        coef * a.flatten()
                        for (_, coef), a in zip(stencils, self.alpha[k : k + count], strict=True)
                    ]
                )
                self._cache.append((indices, folded))
        return self._cache

    def _forward(self, image):
        if self._cached() is not None:
            return super()._forward(image)
        flat = image.flatten(1)
        result = torch.zeros_like(flat)
        for pose, alpha in zip(self.homographies, self.alpha, strict=True):
            indices, coefficients, _ = self._stencil(pose)
            result = result + alpha.flatten() * (flat[:, indices] * coefficients).sum(1)
        return result.reshape_as(image) * self.mask

    def _adjoint(self, residual):
        if self._cached() is not None:
            return super()._adjoint(residual)
        flat = (residual * self.mask).flatten(1)
        result = torch.zeros_like(flat)
        for pose, alpha in zip(self.homographies, self.alpha, strict=True):
            indices, coefficients, _ = self._stencil(pose)
            source = (flat[:, None] * coefficients * alpha.flatten()).flatten(1)
            result = result.scatter_add(1, indices.flatten()[None].expand(len(flat), -1), source)
        return result.reshape_as(residual)

    @torch.no_grad()
    def diagonal(self, support, rows=8192):
        """Exact diag(Aᵀ M A), diag(Aᵀ M), summing coincident entries before squaring."""
        n = self._pixels.shape[1]
        stencils = [
            (self._stencil(p)[:2], a.flatten())
            for p, a in zip(self.homographies, self.alpha, strict=True)
        ]
        mask = support.flatten().to(self.weights)
        out, own = torch.zeros_like(mask), torch.zeros_like(mask)
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            cols = torch.cat([idx[:, start:stop].flatten() for (idx, _), _ in stencils])
            vals = torch.cat(
                [(coef[:, start:stop] * a[start:stop]).flatten() for (_, coef), a in stencils]
            )
            row = torch.arange(start, stop, device=out.device).repeat(4 * len(stencils))
            keys, inverse = torch.unique(row * n + cols, return_inverse=True)
            sums = torch.zeros(len(keys), dtype=out.dtype, device=out.device).index_add_(
                0, inverse, vals
            )
            rr, cc = keys // n, keys % n
            out.index_add_(0, cc, sums.square() * mask[rr])
            same = rr == cc
            own.index_add_(0, cc[same], sums[same] * mask[rr[same]])
        return out.reshape(self.shape), own.reshape(self.shape)

    def noise_factor(self, support, c, rho):
        # Matches legacy stop-gradient through the operator-derived diagonal.
        d, a = self.diagonal(support & self.mask)
        var = (c.square() * d + 2 * c * rho * a + rho.square()) / (c * d + rho).square()
        return (var / var.mean()).sqrt().clamp(*NOISE_MAP_RANGE)

    def parameter_vjp(self, image, target):
        """d<Ax,target>/d(poses,alpha), restenciling one pose at a time."""
        flat = image.flatten(1)
        target = (target * self.mask).flatten(1)
        hp, ap = [], []
        with torch.enable_grad():
            for h, a in zip(self.homographies, self.alpha, strict=True):
                h, a = h.detach().requires_grad_(), a.detach().requires_grad_()
                indices, coef, _ = self._stencil(h)
                value = ((flat[:, indices] * coef).sum(1) * target * a.flatten()).sum()
                gh, ga = torch.autograd.grad(value, (h, a))
                hp.append(gh)
                ap.append(ga)
        return torch.stack(hp), torch.stack(ap)


class SpatialSolve(torch.autograd.Function):
    """One converged data solve; gradients of c/rho, homographies and exposure weights.

    Observed image and masks are fixed inputs. Exactly the legacy implicit gradient
    tolerances/caps; caller must check all convergence flags before updating weights.
    """

    @staticmethod
    def forward(ctx, c, rho, y, mask, poses, alpha, op, cap, stats):
        c0, r0 = c.detach(), rho.detach()
        rhs = c0 * op.adjoint(y * mask) + r0 * y
        result = conjugate_gradient(_normal(c0, r0, op, mask), rhs, initial=y, steps=cap, rtol=1e-5)
        stats.update(forward_iters=result.iterations, forward_converged=result.converged)
        ctx.save_for_backward(result.image, y, mask, c0, r0, rhs, result.residual)
        ctx.op, ctx.cap, ctx.stats = op, cap, stats
        return result.image

    @staticmethod
    def backward(ctx, grad):
        x, y, mask, c, rho, rhs, residual = ctx.saved_tensors
        op = ctx.op
        with torch.no_grad():
            apply = _normal(c, rho, op, mask)
            ref = conjugate_gradient(
                apply,
                rhs,
                initial=x,
                steps=ctx.cap,
                rtol=GRAD_RTOL[x.dtype]["refine"],
                initial_residual=residual,
            )
            adj = conjugate_gradient(
                apply, grad.contiguous(), steps=ADJOINT_CAP, rtol=GRAD_RTOL[x.dtype]["adjoint"]
            )
            ctx.stats.update(
                refine_iters=ref.iterations,
                refine_converged=ref.converged,
                adjoint_iters=adj.iterations,
                adjoint_converged=adj.converged,
            )
            x, lam = ref.image, adj.image
            error = (y - op.forward(x)) * mask
            gc = (lam * op.adjoint(error)).sum()
            gr = (lam * (y - x)).sum()
            gh, ga = None, None
            if ctx.needs_input_grad[4] or ctx.needs_input_grad[5]:
                gh, ga = op.parameter_vjp(
                    torch.cat((lam, x)), torch.cat((error, -op.forward(lam) * mask))
                )
                gh, ga = c * gh, c * ga
            op.drop_cache()
        return gc, gr, None, None, gh, ga, None, None, None
