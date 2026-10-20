"""019 §15/§16 cache datasets: dihedral augmentation and a resumable per-epoch sampler."""

from pathlib import Path

import torch


def dihedral(k: int, n: int):
    """Transform k in 0..7 on an n x n crop: an image function and the pixel map T (x' = T x)."""
    t, fx, fy = k & 1, (k >> 1) & 1, (k >> 2) & 1
    swap = torch.tensor([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float64)
    flip_x = torch.tensor([[-1.0, 0, n - 1], [0, 1, 0], [0, 0, 1]], dtype=torch.float64)
    flip_y = torch.tensor([[1.0, 0, 0], [0, -1, n - 1], [0, 0, 1]], dtype=torch.float64)
    T = torch.eye(3, dtype=torch.float64)
    for on, m in ((t, swap), (fx, flip_x), (fy, flip_y)):
        T = m @ T if on else T

    def image(a: torch.Tensor) -> torch.Tensor:  # ... x H x W, the same order as T
        a = a.transpose(-1, -2) if t else a
        a = a.flip(-1) if fx else a
        return a.flip(-2) if fy else a

    return image, T


class EpochSampler(torch.utils.data.Sampler):
    """One fixed permutation per epoch (seeded by the epoch): a resumed run replays the order.
    Indices encode (epoch, item) as epoch * n + item, so augmentation can be seeded by both."""

    def __init__(self, n: int, shuffle: bool, epoch_fn=None):
        # epoch_fn (e.g. global_step // steps_per_epoch) overrides Lightning's set_epoch, which
        # advances one epoch too far when resuming from an epoch-end checkpoint (lightning 2.6)
        self.n, self.shuffle, self.epoch, self.epoch_fn = n, shuffle, 0, epoch_fn

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        self.epoch = self.epoch_fn() if self.epoch_fn else self.epoch
        order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.epoch))
        order = order if self.shuffle else torch.arange(self.n)
        return iter((self.epoch * self.n + order).tolist())


class RefinerCache(torch.utils.data.Dataset):
    """§16: ref_*.pt shards (x_k fp16, x uint8, support). Held-out = case % 20 == 0 (monitor
    only). With `augment`, one dihedral per (epoch, crop) on x_k, x and support together."""

    def __init__(self, folder: Path, val: bool, augment: bool):
        self.items = [
            row
            for shard in sorted(Path(folder).glob("ref_*.pt"))
            for row in torch.load(shard)
            if (row["case"] % 20 == 0) == val
        ]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        epoch, crop = divmod(i, len(self.items))
        row = self.items[crop]
        item = {"x_k": row["x_k"].float(), "x": row["x"].float() / 255, "support": row["support"]}
        if self.augment:
            g = torch.Generator().manual_seed(epoch * 1_000_003 + crop)
            image, _ = dihedral(int(torch.randint(8, (1,), generator=g)), item["x"].shape[-1])
            item = {k: image(v) for k, v in item.items()}
        return item
