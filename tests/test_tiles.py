"""gyrorestore.tiles: the GT-side tile map and the window keep mask."""

import torch

from gyrorestore.tiles import residual_tiles, tile_ok


def test_tile_map_masks_only_tiles_above_tau():
    e2 = torch.zeros(64, 96)
    e2[:32, 32:64] = 4.0  # tile (0, 1): rms 2 σ_n > τ
    counted = torch.ones(64, 96)
    counted[32:, :32] = 0  # tile (1, 0): nothing counted → NaN → kept
    tiles = residual_tiles(e2, counted)
    assert tiles.shape == (2, 3) and tiles[0, 1] == 2.0 and tiles[1, 0].isnan()
    ok = tile_ok(tiles, 16, 16, size=32)  # window straddling 4 tiles
    assert not ok[:16, 16:].any() and ok[16:].all() and ok[:16, :16].all()
