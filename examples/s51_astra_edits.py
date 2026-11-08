"""Opt-in, inference-only mass-aware SAB intervention for existing PMA checkpoints.

Both §33 KernelSetEncoder and §50 NativePMA.encoder share this interface. No
checkpoint tensor or vendored source changes. Defaults are restored on exit.
"""

from contextlib import contextmanager

import torch
from torch import Tensor

from gyrorestore.kernel_set import MASS_MIN, KernelSetEncoder


def mass_aware_sab(sab, x: Tensor, mass: Tensor, mask: Tensor | None = None) -> Tensor:
    """SAB with the physical knot mass as a key prior, preserving its learned maps.

    x is (cells, knots, features); mass is (cells, knots). As in the existing
    encoder, masses below MASS_MIN are padding. All-padding rows use the original
    finite fallback. Splitting invariance applies above this padding threshold.
    """
    if mass.shape != x.shape[:2]:
        raise ValueError("mass must match the SAB batch and knot dimensions")
    if not torch.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("knot masses must be finite and nonnegative")
    blocked = mass < MASS_MIN
    if mask is not None:
        blocked = blocked | mask
    blocked = blocked & ~blocked.all(dim=1, keepdim=True)
    mab = sab.mab
    cells, knots = mass.shape
    bias = mass.clamp_min(MASS_MIN).log().to(x)
    bias = bias.masked_fill(blocked, float("-inf"))
    bias = bias[:, None, None, :].expand(cells, mab.attn.num_heads, knots, knots)
    bias = bias.reshape(cells * mab.attn.num_heads, knots, knots)
    attention = mab.attn(x, x, x, attn_mask=bias, need_weights=False)[0]
    h = mab.ln1(x + attention)
    return mab.ln2(h + mab.ff(h))


@contextmanager
def mass_aware_encoder(encoder: KernelSetEncoder):
    """Temporarily use mass-aware SAB in one encoder, including NativePMA.encoder.

    Use only for sequential eval-mode forwards; the scoped method override is not
    thread-safe. All embedding, PMA, projection, weights, and outputs keep their
    original interfaces. Nested contexts and exceptions restore prior methods.
    """
    if encoder.training:
        raise ValueError("mass-aware intervention requires eval mode")
    old_forward = encoder.forward
    prior_forward = encoder.__dict__.get("forward")

    def forward(d, t, m, grid):
        batch, cells, knots, _ = d.shape
        masses = m[:, None, :].expand(batch, cells, knots).reshape(batch * cells, knots)
        prior_sab = encoder.sab.__dict__.get("forward")

        def weighted(x, mask=None):
            return mass_aware_sab(encoder.sab, x, masses, mask)

        encoder.sab.forward = weighted
        try:
            return old_forward(d, t, m, grid)
        finally:
            if prior_sab is None:
                del encoder.sab.forward
            else:
                encoder.sab.forward = prior_sab

    encoder.forward = forward
    try:
        yield encoder
    finally:
        if prior_forward is None:
            del encoder.forward
        else:
            encoder.forward = prior_forward
