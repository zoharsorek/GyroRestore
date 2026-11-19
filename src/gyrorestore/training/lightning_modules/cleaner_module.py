"""019 §77w CleanerLightningModule: gyrorestore.cleaner.Cleaner from scratch on (y, H x) pairs.
One loss, the task's: L1 of ŷ to H x on the operator support (clipped highlights included: the
cleaner must restore them). val/psnr is ŷ's PSNR to H x on the support (linear, peak 1);
val/psnr_y is the uncleaned y's (reference, constant)."""

from __future__ import annotations

from typing import Any

import torch
from ml_collections import ConfigDict
from torch import Tensor, nn

from gyrorestore.cleaner import Cleaner
from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.losses.chain import masked_l1


def psnr(x: Tensor, ref: Tensor, mask: Tensor) -> Tensor:
    err = ((x - ref).square().mean(1, keepdim=True) * mask).sum((1, 2, 3))
    return (10 * torch.log10(mask.sum((1, 2, 3)).clamp_min(1) / err.clamp_min(1e-12))).mean()


class CleanerLightningModule(BaseLightningModule):
    def __init__(self, config: ConfigDict) -> None:
        super().__init__()
        self.model = Cleaner(**config.model)
        self.loss_fns = nn.ModuleDict()
        self.loss_weights = {"image_l1": 1.0}
        self.optim_cfg = config.training.optim
        self.scheduler_cfg = config.training.get("scheduler")

    def _step(self, batch: dict[str, Any], stage: str) -> Tensor:
        out = self.model(batch["y"], batch["feats"])
        region = batch["support"]
        terms = {"image_l1": masked_l1(out, batch["target"], region)}
        total = self.log_terms(terms, self.loss_weights, stage, out.shape[0])
        kw = dict(on_step=stage == "train", on_epoch=True, batch_size=out.shape[0])
        self.log(f"{stage}/psnr", psnr(out.detach(), batch["target"], region), **kw)
        if stage == "val":
            self.log("val/psnr_y", psnr(batch["y"], batch["target"], region), **kw)
        return total

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "val")
