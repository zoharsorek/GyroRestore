"""019 §77p: GyroBlur-Synth TRAIN crops with the exact-gyro H, observed through GyroDeblurNet's
own RSBlur synthesis (saturation, colour round trip, PG noise) or the consistent y = H x.

The pool (examples/s77p_prior.py pool) caches one record per crop: sharp x, avg_blur, sat_mask,
H x (float64 MotionBlur, zero outside the support), the support and the 81 poses (h, w). A sample
draws its observation at load time from a generator seeded by (seed, index, draw):
  "dataset"     rsblur.synthesize(avg_blur, sat_mask, a fresh rsblur.sample draw, PG noise)
  "consistent"  H x inside the support, avg_blur outside, + N(0, s²), s from `gaussian`
It also returns the blind σ (floored, as current8) and the data mask support ∧ ¬light_y.

019 §77r `perturbed_share`: that share of samples gets the model operator H′ from a perturbed gyro
(perturb.sample with dr, the §26/§31 frozen ranges, which includes its 20% clean = B6-fair
supplement noise only), drawn per (seed, case, draw); the observation is unchanged (the world).
Object draws are dropped: objects act on the world, which the stored observation already fixes.
The data mask is then support ∧ support(H′) ∧ ¬light_y; `support` (the loss region) stays exact.
"""

from __future__ import annotations

import os
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation
from torch.utils.data import Dataset

from gyrorestore import rsblur
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma

FLOOR = 0.005  # current8's blind-σ floor
GYRO_ROOT = Path(
    os.environ.get("GYRO_ROOT", "/Volumes/PortableSSD/Zohar Research/repo-data/GyroBlur-Synth")
)
FRAME = (720, 1280)  # S frame (height, width): the perturbation's pivot range
POSES = 81
LIGHT, LIGHT_RADIUS = 0.98, 3  # s_fair_eval.light_y


def light_y(y: torch.Tensor) -> torch.Tensor:
    """s_fair_eval.light_y on C×H×W: any channel ≥ 0.98, dilated by 3 px."""
    sat = (y >= LIGHT).any(0).numpy()
    size = 2 * LIGHT_RADIUS + 1
    return torch.from_numpy(binary_dilation(sat, structure=np.ones((size, size), bool)))


def observe(rec: dict, kind: str, rng: np.random.Generator, mats, gaussian=(0.0, 0.005, 0.01)):
    """One observation of a pool record (C×H×W float32)."""
    if kind == "dataset":
        g = torch.Generator().manual_seed(int(rng.integers(2**62)))
        blur, sat = (rec[k].permute(1, 2, 0) for k in ("blur", "sat"))
        return rsblur.synthesize(blur, sat, rsblur.sample(rng), mats, g).permute(2, 0, 1)
    filled = torch.where(rec["support"], rec["hx"], rec["blur"])
    s = float(rng.choice(gaussian))
    noise = torch.from_numpy(rng.standard_normal(filled.shape).astype(np.float32))
    return filled + s * noise


class ExactHCrops(Dataset):
    """pool: directory of <case>.pt records; cases: the ids to use (pool manifest order);
    consistent_share: probability of a "consistent" sample; fixed: the same draw at every load
    (val), else a new draw per load, counted per item (train; needs num_workers = 0)."""

    def __init__(self, pool: str, cases: list[int], seed: int = 0, consistent_share: float = 0.25,
                 fixed: bool = False, perturbed_share: float = 0.0):  # fmt: skip
        self.pool, self.cases, self.seed = Path(pool), list(cases), seed
        self.share, self.fixed, self.perturbed = consistent_share, fixed, perturbed_share
        self.stream = None
        self.mats = rsblur.matrices()
        self.loads = [0] * len(self.cases)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int) -> dict:
        rec = torch.load(self.pool / f"{self.cases[i]:06d}.pt", weights_only=True)
        rec = {k: v.float() if torch.is_tensor(v) and v.dtype == torch.float16 else v  # slim pack
               for k, v in rec.items()}  # fmt: skip
        draw = 0 if self.fixed else self.loads[i]
        self.loads[i] += 1
        rng = np.random.default_rng([self.seed, self.cases[i], draw])
        kind = "consistent" if rng.random() < self.share else "dataset"
        y = observe(rec, kind, rng, self.mats).float()
        h, w, support = rec["h"], rec["w"], rec["support"]
        perturbed = rng.random() < self.perturbed
        if perturbed:
            h, w = self.perturbed_poses(rec, i, draw)
            support = support & MotionBlur(h, w, tuple(y.shape[-2:]), cache_entries=0).mask
        mask = support & ~light_y(y)
        sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy()), FLOOR)
        return dict(
            case=self.cases[i],
            x=rec["x"],
            y=y,
            mask=mask,
            sigma=sigma,
            h=h,
            w=w,
            support=rec["support"],
            consistent=kind == "consistent",
            perturbed=perturbed,
        )

    def perturbed_poses(self, rec: dict, i: int, draw: int):
        from gyrorestore import hprime, perturb
        from gyrorestore.benchmark import K

        if self.stream is None:
            self.stream = hprime.stream(GYRO_ROOT)
        case = self.cases[i]
        p = perturb.sample(random.Random(f"s77r-{self.seed}-{case}-{draw}"), FRAME[1], FRAME[0],
                           dr=True)  # fmt: skip
        g = hprime.geometry(case, draw, replace(p, obj={}), rec["box"], POSES, *self.stream, K)
        return hprime.poses(g)

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        if len(batch) != 1:
            raise ValueError("one crop per batch (each has its own H)")
        return batch[0]
