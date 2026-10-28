"""Dataloader builder: per-stage batch size and order from config.data, a pinned order for train."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class SeededBudgetSampler(Sampler[int]):
    """`length` indices per epoch drawn from a permutation seeded by (seed, epoch): an epoch is a
    fixed batch budget, and a resumed run replays the same order."""

    def __init__(self, n: int, length: int, seed: int) -> None:
        self.n, self.length, self.seed, self.epoch = n, length, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.length

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        reps = -(-self.length // self.n)
        order = torch.cat([torch.randperm(self.n, generator=g) for _ in range(reps)])
        return iter(order[: self.length].tolist())


def build_dataloaders(datasets: dict[str, Dataset], data: Any, seed: int) -> dict[str, DataLoader]:
    """Train: SeededBudgetSampler(batches_per_epoch × batch_size); val/test: in order.

    datasets: stage -> dataset.
    data: config.data (per stage batch_size; train batches_per_epoch; num_workers).
    seed: the run seed.
    Returns: stage -> dataloader.
    """
    out = {}
    for stage, ds in datasets.items():
        spec = data[stage]
        kw: dict[str, Any] = {
            "batch_size": spec["batch_size"],
            "num_workers": data.get("num_workers", 0),
            "collate_fn": getattr(ds, "collate_fn", None),
        }
        if stage == "train":
            length = spec["batches_per_epoch"] * spec["batch_size"]
            kw["sampler"] = SeededBudgetSampler(len(ds), length, seed)
        out[stage] = DataLoader(ds, **kw)
    return out
