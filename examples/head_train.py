#!/usr/bin/env python3
"""019 §15 stage 2: train the refinement head on a FROZEN backbone's cached outputs (Lightning).

Data: head_cache shards (common_NNNN.pt + xk_ARM_NNNN.pt). 5% of crops, by case id
(case % 20 == 0), are a train-split validation set, monitored only. Each crop gets one of 8
dihedral transforms, chosen from (epoch, index): images, masks AND poses (H' = T H T^-1, pixel
coordinates) move together. The head sees [x_k, y, H^T(Hx_k - y), Hx_k - y, valid, saturation]
from RefineHead.features.
Loss: PSNR loss (mean over crops of 10 log10 MSE on the support). AdamW 5e-4, wd 0, 1k-step linear
warm-up, cosine to 1e-7, grad clip 1.0, batch 8. The LAST checkpoint ships; no selection on val.
Resume granularity: epoch boundary (last.ckpt each epoch; an epoch is minutes on an L4).
Tags: PACE / GATE_PACE_FAIL (exit 3 after the epoch's last.ckpt), HEAD_DONE.

    python examples/head_train.py --cache DIR --arm a|p --drunet DRUNET [--weights s13A.pt] \
        --out DIR [--persist DRIVE_DIR] --epochs 30
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import lightning as L
import torch

sys.path.insert(0, str(Path(__file__).parent))
from head_cache import backbone  # noqa: E402

from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.refine import RefineHead  # noqa: E402

PEAK, FLOOR, WARMUP = 5e-4, 1e-7, 1000


def dihedral(k, n):
    """Transform k in 0..7 on an n x n crop: an image function and the pixel map T (x' = T x)."""
    t, fx, fy = k & 1, (k >> 1) & 1, (k >> 2) & 1
    swap = torch.tensor([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float64)
    flip_x = torch.tensor([[-1.0, 0, n - 1], [0, 1, 0], [0, 0, 1]], dtype=torch.float64)
    flip_y = torch.tensor([[1.0, 0, 0], [0, -1, n - 1], [0, 0, 1]], dtype=torch.float64)
    T = torch.eye(3, dtype=torch.float64)
    for on, m in ((t, swap), (fx, flip_x), (fy, flip_y)):
        T = m @ T if on else T

    def image(a):  # ... x H x W, the same order as T
        a = a.transpose(-1, -2) if t else a
        a = a.flip(-1) if fx else a
        return a.flip(-2) if fy else a

    return image, T


def transform(item, k):
    n = item["y"].shape[-1]
    image, T = dihedral(k, n)
    h = (T @ item["h"].double() @ torch.linalg.inv(T)).to(item["h"].dtype)
    return {**item, "h": h} | {key: image(item[key]) for key in ("y", "x", "x_k", "support")}


class Cache(torch.utils.data.Dataset):
    """All crops of an arm; index i encodes (epoch, crop) as epoch * len + crop (EpochSampler)."""

    def __init__(self, folder, arm, val, augment):
        self.items = []
        for common in sorted(Path(folder).glob("common_*.pt")):
            xk = common.with_name(common.name.replace("common_", f"xk_{arm}_"))
            if not xk.exists():
                continue
            for c, x_k in zip(torch.load(common), torch.load(xk), strict=True):
                if (c["case"] % 20 == 0) == val:
                    self.items.append(c | {"x_k": x_k})
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        epoch, crop = divmod(i, len(self.items))
        item = self.items[crop]
        item = {k: (v.float() if k in ("y", "x_k") else v) for k, v in item.items()}
        item["x"] = item["x"].float() / 255
        if self.augment:
            g = torch.Generator().manual_seed(epoch * 1_000_003 + crop)
            item = transform(item, int(torch.randint(8, (1,), generator=g)))
        return item


class EpochSampler(torch.utils.data.Sampler):
    """One fixed permutation per epoch (seeded by the epoch): a resumed run replays the order."""

    def __init__(self, n, shuffle):
        self.n, self.shuffle, self.epoch = n, shuffle, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __iter__(self):
        order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.epoch))
        order = order if self.shuffle else torch.arange(self.n)
        return iter((self.epoch * self.n + order).tolist())


def collate(items):
    return items


class HeadModule(L.LightningModule):
    def __init__(self, total_steps):
        super().__init__()
        self.head, self.total = RefineHead(), total_steps

    def loss(self, batch):
        feats, targets, supports = [], [], []
        for item in batch:
            d = self.device
            op = MotionBlur(item["h"].to(d), item["w"].to(d), item["y"].shape[-2:])
            feats.append(self.head.features(item["x_k"].to(d), item["y"].to(d), op, op.mask))
            targets.append(item["x"].to(d) - item["x_k"].to(d))
            supports.append(item["support"].to(d))
        out = self.head.correction(torch.stack(feats)).float()
        mse = [
            ((o - t).square().sum(0)[s].mean() / 3)
            for o, t, s in zip(out, targets, supports, strict=True)
        ]
        return torch.stack([10 * torch.log10(m + 1e-10) for m in mse]).mean()  # -PSNR, per crop

    def training_step(self, batch, _):
        loss = self.loss(batch)
        self.log("train_loss", loss, prog_bar=True, batch_size=len(batch))
        self.log("lr", self.optimizers().param_groups[0]["lr"], batch_size=len(batch))
        return loss

    def validation_step(self, batch, _):
        self.log("val_psnr_gain", -self.loss(batch), batch_size=len(batch), on_epoch=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.head.parameters(), lr=PEAK, weight_decay=0.0)

        def factor(step):
            if step < WARMUP:
                return (step + 1) / WARMUP
            p = min(1.0, (step - WARMUP) / max(1, self.total - WARMUP))
            return (FLOOR + (PEAK - FLOOR) * 0.5 * (1 + math.cos(math.pi * p))) / PEAK

        sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


class PaceGate(L.Callback):
    """s/step over `window` steps from the first step >= `start` (in this process); projected
    full-run hours > budget -> GATE_PACE_FAIL, stop at the next epoch boundary (last.ckpt is
    saved there, so a resume is exact), exit 3. Always prints PACE."""

    def __init__(self, start, window, budget_hours):
        self.start, self.window, self.budget = start, window, budget_hours
        self.mark, self.failed = None, False

    def on_train_batch_end(self, trainer, *_):
        step = trainer.global_step
        if self.mark is None and step >= self.start:
            self.mark = (step, time.perf_counter())
        elif self.mark and self.mark[0] >= 0 and step - self.mark[0] >= self.window:
            s_step = (time.perf_counter() - self.mark[1]) / (step - self.mark[0])
            total = trainer.estimated_stepping_batches
            pace = {"stage": "train", "step": step, "s_per_step": s_step,
                    "projected_h": s_step * total / 3600, "budget_h": self.budget}  # fmt: skip
            print("PACE", json.dumps(pace), flush=True)
            self.mark = (-1, 0.0)  # measured once
            if pace["projected_h"] > self.budget:
                print("GATE_PACE_FAIL", json.dumps(pace), flush=True)
                self.failed = True

    def on_train_epoch_end(self, trainer, *_):
        trainer.should_stop = trainer.should_stop or self.failed


def loaders(cache, arm, batch, workers):
    train, val = Cache(cache, arm, False, True), Cache(cache, arm, True, False)
    make = lambda d, s: torch.utils.data.DataLoader(  # noqa: E731
        d, batch_size=batch, sampler=EpochSampler(len(d), s), collate_fn=collate,
        num_workers=workers, persistent_workers=False,
    )  # fmt: skip
    return make(train, True), make(val, False)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--arm", choices=("a", "p"), required=True)
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--persist", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stop-epochs", type=int, help="tests: simulate a kill at this epoch")
    parser.add_argument("--budget-hours", type=float, default=float("inf"))
    parser.add_argument("--pace-start", type=int, default=1000, help="after warm-up")
    parser.add_argument("--pace-window", type=int, default=200)
    args = parser.parse_args(argv)
    L.seed_everything(0, workers=True)
    train, val = loaders(args.cache, args.arm, args.batch, args.workers)
    module = HeadModule(args.epochs * len(train))
    ckpt_dir = args.persist or args.out
    gate = PaceGate(args.pace_start, args.pace_window, args.budget_hours)
    trainer = L.Trainer(
        max_epochs=args.stop_epochs or args.epochs, accelerator=args.device, gradient_clip_val=1.0,
        precision="bf16-mixed" if torch.cuda.is_available() and args.device != "cpu" else "32-true",
        default_root_dir=args.out, log_every_n_steps=25, enable_progress_bar=False,
        callbacks=[
            gate,  # Lightning runs ModelCheckpoint last, so last.ckpt is saved at the stop epoch
            L.pytorch.callbacks.ModelCheckpoint(
                dirpath=ckpt_dir, save_last=True, save_top_k=0, every_n_epochs=1,
                save_on_train_epoch_end=True,
            ),
        ],
    )  # fmt: skip
    last = ckpt_dir / "last.ckpt"
    trainer.fit(module, train, val, ckpt_path=last if last.exists() else None)
    if gate.failed:
        raise SystemExit(3)
    head = {k: v.cpu() for k, v in module.head.state_dict().items()}
    merged = backbone(args.arm, args.weights, args.drunet, torch.device("cpu")).state_dict()
    merged |= {f"head.{k}": v for k, v in head.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(head, args.out / f"head_{args.arm}.pt")
    torch.save(merged, args.out / f"merged_{args.arm}.pt")
    print("HEAD_DONE", trainer.global_step, flush=True)
    return module, trainer


if __name__ == "__main__":
    main()  # exit 3 via SystemExit on GATE_PACE_FAIL
