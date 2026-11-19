"""019 §77w: (y, H x) pairs for the observation cleaner, from the §77p pool (exact-gyro H).

y      a GyroDeblurNet-recipe observation: rsblur.synthesize(avg_blur, sat_mask, a fresh
       rsblur.sample draw, PG noise), exact_h.observe(kind="dataset")
target H x inside the support, avg_blur outside (the filled consistent observation, §77o-b)
Train draws a new observation per load from the worker's torch RNG (seed_everything(workers=True)
makes it reproducible); val (`fixed`) uses `draws` fixed draws per id, seeded by (seed, case, k).
Also returns the cleaner features (computed here, on CPU).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from gyrorestore import rsblur
from gyrorestore.cleaner import Cleaner
from gyrorestore.training.datasets.exact_h import observe


class CleanerPairs(Dataset):
    def __init__(self, pool: str, cases: list[int], seed: int = 0, fixed: bool = False,
                 draws: int = 4):  # fmt: skip
        self.pool, self.seed, self.fixed = Path(pool), seed, fixed
        self.items = [(c, k) for c in cases for k in range(draws)] if fixed else list(cases)
        self.mats = rsblur.matrices()

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        case, k = self.items[i] if self.fixed else (self.items[i], None)
        rec = torch.load(self.pool / f"{case:06d}.pt", weights_only=True)
        small = (torch.float16, torch.uint8)  # the slim VM pack
        rec = {k_: v.float() if torch.is_tensor(v) and v.dtype in small else v
               for k_, v in rec.items()}  # fmt: skip
        key = [self.seed, case, k] if self.fixed else int(torch.randint(2**62, (1,)))
        y = observe(rec, "dataset", np.random.default_rng(key), self.mats).float()
        support = rec["support"]
        target = torch.where(support, rec["hx"], rec["blur"]).float()
        return dict(y=y, target=target, feats=Cleaner.features(y, support, rec["field"]),
                    support=support[None].float())  # fmt: skip
