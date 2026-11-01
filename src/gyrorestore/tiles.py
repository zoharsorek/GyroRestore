"""019 §32 GT-side tile loss mask (user 1 Nov): a frame's residual map at the true correction,
per TILE² tile in σ_n units (stored at data generation, s30_table.tile_record), and the window's
keep mask (datasets.frames). Outside training/ so the gate scripts' closure stays as audited."""

from __future__ import annotations

import torch
from torch import Tensor

TILE, TILE_TAU = 32, 1.0  # 32² frame tiles; τ in σ_n


def residual_tiles(e2: Tensor, counted: Tensor) -> Tensor:
    """Frame tile map: rms over each TILE² tile's counted pixels (NaN: none counted).

    e2: H×W squared residual in σ_n units (channel mean); counted: H×W 0/1.
    Returns: ceil(H/TILE)×ceil(W/TILE) float32.
    """
    from torch.nn import functional as F

    pad = (0, (-e2.shape[1]) % TILE, 0, (-e2.shape[0]) % TILE)
    num = F.avg_pool2d(F.pad(e2 * counted, pad)[None, None], TILE)[0, 0]
    den = F.avg_pool2d(F.pad(counted.float(), pad)[None, None], TILE)[0, 0]
    return torch.where(den > 0, (num / den.clamp_min(1e-12)).sqrt(), torch.nan).float()


def tile_ok(tiles: Tensor, top: int, left: int, size: int = 384) -> Tensor:
    """size×size bool for the window at (top, left): pixel's frame tile ≤ TILE_TAU (NaN: kept)."""
    full = tiles.repeat_interleave(TILE, 0).repeat_interleave(TILE, 1)
    return ~(full[top : top + size, left : left + size] > TILE_TAU)
