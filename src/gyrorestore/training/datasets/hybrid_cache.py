"""019 §77t: the precomputed §77t samples (examples/s77t_hybrid.py cache): y, x, x_phys, H′x_phys,
data mask, exact support and the GyroDeblurNet field of H′, as float32 tensors."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

FLOATS = ("y", "x", "x_phys", "hx_phys", "field")


class HybridCache(Dataset):
    def __init__(self, cache: str, split: str):
        self.cache = Path(cache)
        self.names = json.loads((self.cache / "manifest.json").read_text())["splits"][split]

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int) -> dict:
        r = torch.load(self.cache / self.names[i], weights_only=True)
        out = {k: r[k].float() for k in FLOATS}
        out["mask"] = r["mask"][None].float()
        out["support"] = r["support"][None].float()
        return out
