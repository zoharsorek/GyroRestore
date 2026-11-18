"""019 §77t HybridLightningModule: gyrorestore.hybrid.Hybrid (arm G / E / C) from the released
GyroDeblurNet weights, on the cached physics samples. One loss, the task's: image_l1 to the sharp
crop on the exact support. val/psnr is display PSNR on the same region; val/psnr_phys is the
frozen chain's x_phys on it (reference, constant across arms)."""

from __future__ import annotations

from typing import Any

import torch
from ml_collections import ConfigDict
from torch import Tensor, nn

from gyrorestore.hybrid import Hybrid
from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.losses.chain import masked_l1


def display_psnr(x: Tensor, ref: Tensor, mask: Tensor) -> Tensor:
    """Per-sample unrolled_module.display_psnr (8-bit display gamma, channel-mean error), meaned."""
    x, ref = (((v.clamp(0, 1) ** (1 / 2.2)) * 255).floor() / 255 for v in (x, ref))
    err = (x - ref).square().mean(1, keepdim=True)
    mse = (err * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)
    return (10 * torch.log10(1 / mse)).mean()


class HybridLightningModule(BaseLightningModule):
    def __init__(self, config: ConfigDict) -> None:
        super().__init__()
        self.model = Hybrid(config.model.arm, config.model.gdn_checkpoint)
        self.loss_fns = nn.ModuleDict()
        self.loss_weights = {"image_l1": 1.0}
        self.optim_cfg = config.training.optim
        self.scheduler_cfg = config.training.get("scheduler")

    def _step(self, batch: dict[str, Any], stage: str) -> Tensor:
        out = self.model(batch["y"], batch["field"], batch["x_phys"], batch["hx_phys"],
                         batch["mask"])  # fmt: skip
        region = batch["support"]
        terms = {"image_l1": masked_l1(out, batch["x"], region)}
        total = self.log_terms(terms, self.loss_weights, stage, out.shape[0])
        kw = dict(on_step=stage == "train", on_epoch=True, batch_size=out.shape[0])
        self.log(f"{stage}/psnr", display_psnr(out.detach(), batch["x"], region), **kw)
        if stage == "val":
            self.log("val/psnr_phys", display_psnr(batch["x_phys"], batch["x"], region), **kw)
        return total

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "val")
