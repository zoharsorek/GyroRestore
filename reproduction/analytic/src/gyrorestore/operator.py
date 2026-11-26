"""Exposure-weighted bilinear gathers and their exact discrete scatter transpose."""

import torch
from torch import Tensor

# Fixed-pose operators up to this many stencil entries (4 x poses x pixels) precompute
# their gather indices and weights once (about 12 bytes each); larger ones stream per pose.
# Cached poses are applied in blocks of at most BLOCK_ENTRIES entries, which bounds the
# C x entries temporary of each gather/scatter.
CACHE_ENTRIES = 25_000_000
BLOCK_ENTRIES = 8_000_000


class MotionBlur:
    """A matrix-free linear operator on C x H x W images.

    Homographies map observation pixel centers into the reference sharp image.
    Sampling is zero-extended. By default only full-exposure in-bounds observations
    are retained. An explicit mask freezes support for parameter sensitivity tests.
    Stencils are streamed per pose, avoiding Q full-resolution stored grids.
    """

    def __init__(
        self,
        homographies: Tensor,
        weights: Tensor,
        shape: tuple[int, int],
        *,
        mask: Tensor | None = None,
        cache_entries: int | None = None,
        gather_adjoint: bool = False,
    ):
        if homographies.ndim != 3 or homographies.shape[1:] != (3, 3):
            raise ValueError("homographies must have shape Q x 3 x 3")
        if not homographies.is_floating_point() or not homographies.isfinite().all():
            raise ValueError("homographies must be finite floating-point tensors")
        if weights.shape != (len(homographies),) or not len(weights):
            raise ValueError("one weight is required per pose")
        if weights.dtype != homographies.dtype or weights.device != homographies.device:
            raise ValueError("weights and poses must share dtype and device")
        if (
            not weights.isfinite().all()
            or (weights < 0).any()
            or not torch.allclose(weights.sum(), weights.new_tensor(1))
        ):
            raise ValueError("weights must be nonnegative and sum to one")
        if len(shape) != 2 or any(type(n) is not int or n < 2 for n in shape):
            raise ValueError("image shape must contain two integers >= 2")
        self.homographies, self.weights, self.shape = homographies, weights, shape
        h, w = shape
        y, x = torch.meshgrid(
            torch.arange(h, device=weights.device),
            torch.arange(w, device=weights.device),
            indexing="ij",
        )
        self._pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1).to(weights)
        if mask is None:
            mask = torch.ones(shape, dtype=torch.bool, device=weights.device)
            for pose, weight in zip(homographies, weights, strict=True):
                if weight > 0:
                    mask = mask & self._stencil(pose)[2].reshape(shape)
        if mask.shape != shape or mask.dtype != torch.bool or mask.device != weights.device:
            raise ValueError("mask must be boolean H x W on the operator device")
        if not mask.any():
            raise ValueError("exposure has no valid observations")
        self.mask = mask.detach().clone()
        self.calls = {"forward": 0, "adjoint": 0}
        self._cache = None
        self.cache_entries = CACHE_ENTRIES if cache_entries is None else cache_entries
        # Cached adjoint as a padded per-target gather (no scatter_add: deterministic on CUDA
        # without the sort-based fallback, 3.4-8.4x slower on the L4, 019 §32 smoke 2).
        self.gather_adjoint, self._transpose = gather_adjoint, None

    def _stencil(self, pose: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h, w = self.shape
        points = pose @ self._pixels
        front = points[2] > 1e-8
        denominator = torch.where(front, points[2], torch.ones_like(points[2]))
        u, v = points[0] / denominator, points[1] / denominator
        valid = front & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        u, v = u.clamp(-1, w), v.clamp(-1, h)
        left, top = u.floor().long(), v.floor().long()
        dx, dy = u - left, v - top
        ix = torch.stack((left, left + 1, left, left + 1))
        iy = torch.stack((top, top, top + 1, top + 1))
        coefficients = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy))
        support = front & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        indices = iy.clamp(0, h - 1) * w + ix.clamp(0, w - 1)
        return indices, coefficients * support, valid

    def drop_cache(self) -> None:
        """Free the cached stencils (rebuilt on the next call): bounds memory when many
        operators with large caches are alive at once."""
        self._cache = self._transpose = None

    def _check_image(self, image: Tensor):
        if image.ndim != 3 or tuple(image.shape[-2:]) != self.shape or image.shape[0] < 1:
            raise ValueError("image must have shape C x H x W matching the operator")
        if image.dtype != self.weights.dtype or image.device != self.weights.device:
            raise ValueError("image and operator must share dtype and device")

    def forward(self, image: Tensor) -> Tensor:
        self._check_image(image)
        self.calls["forward"] += 1
        if not self._differentiable_poses():
            return _Linear.apply(image, self, False)
        return self._forward(image)

    def adjoint(self, residual: Tensor) -> Tensor:
        self._check_image(residual)
        self.calls["adjoint"] += 1
        if not self._differentiable_poses():
            return _Linear.apply(residual, self, True)
        return self._adjoint(residual)

    def _differentiable_poses(self) -> bool:
        return self.homographies.requires_grad or self.weights.requires_grad

    def _cached(self):
        """Blocks of stacked indices and weight-folded coefficients for fixed poses."""
        pixels = self._pixels.shape[1]
        if self._cache is None and 4 * len(self.weights) * pixels <= self.cache_entries:
            per_block = max(1, BLOCK_ENTRIES // (4 * pixels))
            cache = []
            for k in range(0, len(self.weights), per_block):  # one block's stencils at a time
                weights = self.weights[k : k + per_block]
                stencils = [
                    self._stencil(pose)[:2] for pose in self.homographies[k : k + per_block]
                ]
                indices = torch.cat([i for i, _ in stencils])
                folded = torch.cat([c * w for (_, c), w in zip(stencils, weights, strict=True)])
                cache.append((indices, folded))
            self._cache = cache
        return self._cache

    def _transposed(self):
        """Per cache block, the adjoint as a padded gather: for target pixel j, slots k <
        count[j] hold (observation pixel, coefficient) of the entries scattering into j, in
        stable entry order; empty slots point at a zero pad pixel. Built with a stable sort,
        searchsorted and gathers only (deterministic everywhere)."""
        if self._transpose is None:
            pixels = self._pixels.shape[1]
            device = self.weights.device
            blocks = []
            for indices, coefficients in self._cache:
                # zero-coefficient entries (off-support, clamped onto edge pixels) add nothing
                # but would pile onto a few targets and blow up the padded width
                keep = coefficients.flatten().nonzero().squeeze(1)
                target = indices.flatten()[keep]
                count = target.numel()
                target, order = torch.sort(target, stable=True)
                source = (keep[order] % pixels).to(torch.int32)
                coefficient = coefficients.flatten()[keep[order]]
                offsets = torch.searchsorted(target, torch.arange(pixels + 1, device=device))
                counts = offsets[1:] - offsets[:-1]
                slots = torch.arange(int(counts.max()), device=device)
                entry = (offsets[:-1, None] + slots).clamp(max=count - 1)
                valid = slots < counts[:, None]
                pad = torch.full((), pixels, dtype=torch.int32, device=device)
                blocks.append(
                    (
                        torch.where(valid, source[entry], pad),
                        torch.where(valid, coefficient[entry], 0),
                    )
                )
                del keep, target, order, source, coefficient, entry, valid
            self._transpose = blocks
        return self._transpose

    def _forward(self, image: Tensor) -> Tensor:
        cache = None if self._differentiable_poses() else self._cached()
        if cache is not None:
            flat = image.flatten(1)
            sampled = sum((flat[:, i] * c).sum(1) for i, c in cache)
            return sampled.reshape_as(image) * self.mask
        flat = image.flatten(1)
        result = torch.zeros_like(flat)
        for pose, weight in zip(self.homographies, self.weights, strict=True):
            indices, coefficients, _ = self._stencil(pose)
            result = result + weight * (flat[:, indices] * coefficients).sum(1)
        return result.reshape_as(image) * self.mask

    def _adjoint(self, residual: Tensor) -> Tensor:
        cache = None if self._differentiable_poses() else self._cached()
        if cache is not None and self.gather_adjoint:
            flat = (residual * self.mask).flatten(1)
            padded = torch.cat((flat, flat.new_zeros(flat.shape[0], 1)), 1)
            result = torch.zeros_like(flat)
            for source, coefficients in self._transposed():
                result = result + (padded[:, source] * coefficients).sum(-1)
            return result.reshape_as(residual)
        if cache is not None:
            flat = (residual * self.mask).flatten(1)
            result = torch.zeros_like(flat)
            for indices, coefficients in cache:
                source = (flat[:, None, :] * coefficients).flatten(1)
                result = result.scatter_add(
                    1, indices.flatten()[None].expand(flat.shape[0], -1), source
                )
            return result.reshape_as(residual)
        flat = (residual * self.mask).flatten(1)
        result = torch.zeros_like(flat)
        for pose, weight in zip(self.homographies, self.weights, strict=True):
            indices, coefficients, _ = self._stencil(pose)
            source = (flat[:, None, :] * coefficients * weight).flatten(1)
            result = result.scatter_add(
                1, indices.flatten()[None].expand(flat.shape[0], -1), source
            )
        return result.reshape_as(residual)

    def blur_magnitude(self) -> Tensor:
        """Weighted RMS trajectory displacement around its mean, in pixel units."""
        mean = torch.zeros_like(self._pixels[:2])
        second = torch.zeros_like(mean)
        for pose, weight in zip(self.homographies, self.weights, strict=True):
            points = pose @ self._pixels
            # Center before squaring: large pixel coordinates otherwise erase small motion.
            coords = points[:2] / points[2].clamp_min(1e-8) - self._pixels[:2]
            mean = mean + weight * coords
            second = second + weight * coords.square()
        variance = (second - mean.square()).clamp_min(0).sum(0)
        return variance.sqrt().reshape(self.shape) * self.mask


class _Linear(torch.autograd.Function):
    """H or H^T with fixed poses: the backward of a linear map is its transpose.

    Nothing is saved for backward, so unrolled solvers that call H hundreds of times do not
    store per-pose stencils. Used only when the poses themselves need no gradient.
    """

    @staticmethod
    def forward(ctx, image, operator, transpose):
        ctx.operator, ctx.transpose = operator, transpose
        with torch.no_grad():
            return operator._adjoint(image) if transpose else operator._forward(image)

    @staticmethod
    def backward(ctx, grad):
        operator = ctx.operator
        result = operator._forward(grad) if ctx.transpose else operator._adjoint(grad)
        return result, None, None


def valid_mask(homographies: Tensor, weights: Tensor, shape: tuple[int, int]) -> Tensor:
    """MotionBlur(homographies, weights, shape).mask without building the stencils (same ops).

    The validity test of `_stencil` alone, evaluated identically (same dtype, same arithmetic), so
    the result is bit-for-bit the operator's mask at a fraction of the cost (019 §11 R1 workers).
    """
    h, w = shape
    y, x = torch.meshgrid(
        torch.arange(h, device=weights.device),
        torch.arange(w, device=weights.device),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1).to(weights)
    mask = torch.ones(h * w, dtype=torch.bool, device=weights.device)
    for pose, weight in zip(homographies, weights, strict=True):
        if weight > 0:
            points = pose @ pixels
            front = points[2] > 1e-8
            denominator = torch.where(front, points[2], torch.ones_like(points[2]))
            u, v = points[0] / denominator, points[1] / denominator
            mask &= front & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    return mask.reshape(shape)
