"""019 §16: the x_K-only refiner LightningModule and its masked PSNR loss."""

from typing import Any

import torch
from torch import Tensor, nn

from gyrorestore.refine import Refiner
from gyrorestore.training.base import BaseLightningModule, build_from_cls_cfg


class MaskedPSNRLoss(nn.Module):
    """Mean over crops of 10 log10 MSE on the mask (= -PSNR for images in [0, 1])."""

    def forward(self, pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        se = (pred - target).square().sum(1)  # N x H x W, summed over colour
        # crops with an empty mask (e.g. all saturated) have no loss: they were NaN (§16 smoke)
        keep = [(e, m) for e, m in zip(se, mask, strict=True) if m.any()]
        if not keep:
            return pred.sum() * 0
        mse = torch.stack([e[m].mean() / 3 for e, m in keep])
        return (10 * torch.log10(mse + 1e-10)).mean()


class RefinerLightningModule(BaseLightningModule):
    """Trains Refiner on cached x_K (frozen backbone); logs {stage}/loss/*, val/psnr, val/gain."""

    def __init__(self, config: Any):
        super().__init__()
        self.model = Refiner(**config.model)
        self.loss_fns = nn.ModuleDict(
            {spec["name"]: build_from_cls_cfg({"cls": spec["cls"], **spec["params"]})
             for spec in config.losses}
        )  # fmt: skip
        self.loss_weights = {spec["name"]: spec["weight"] for spec in config.losses}
        self.optim_cfg = config.training.optim
        self.scheduler_cfg = config.training.get("scheduler")

    def training_step(self, batch: dict, _: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, _: int) -> Tensor:
        return self._step(batch, "val")

    def _step(self, batch: dict, stage: str) -> Tensor:
        out = self.model(batch["x_k"]).float()
        n, total = len(out), torch.zeros((), device=out.device)
        for name, fn in self.loss_fns.items():
            value = fn(out, batch["x"], batch["support"])
            self.log(f"{stage}/loss/{name}", value, on_step=stage == "train", on_epoch=True,
                     batch_size=n)  # fmt: skip
            total = total + self.loss_weights[name] * value
        self.log(f"{stage}/loss/total", total, on_step=stage == "train", on_epoch=True,
                 prog_bar=True, batch_size=n)  # fmt: skip
        if stage == "val":
            base = self.loss_fns["psnr"](batch["x_k"], batch["x"], batch["support"])
            self.log("val/psnr", -self.loss_fns["psnr"](out, batch["x"], batch["support"]),
                     on_epoch=True, batch_size=n)  # fmt: skip
            self.log("val/gain", base - self.loss_fns["psnr"](out, batch["x"], batch["support"]),
                     on_epoch=True, batch_size=n)  # fmt: skip
        else:
            self.log("lr", self.optimizers().param_groups[0]["lr"], batch_size=n)
        return total
