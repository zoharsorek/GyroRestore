"""019 §16: psistar-style base LightningModule and `cls: "pkg.mod:Attr"` builders."""

import importlib
import math
from typing import Any

import lightning as L
import torch


def import_cls(path: str) -> Any:
    """'pkg.mod:Attr' -> the attribute."""
    module, attr = path.split(":")
    return getattr(importlib.import_module(module), attr)


def build_from_cls_cfg(cfg: Any, *args: Any, **kwargs: Any) -> Any:
    """Build `cfg.cls` with the remaining config entries as keyword arguments."""
    params = {k: v for k, v in dict(cfg).items() if k != "cls"}
    return import_cls(cfg["cls"])(*args, **params, **kwargs)


class WarmupCosine(torch.optim.lr_scheduler.LambdaLR):
    """Linear warm-up for `warmup` steps, then cosine from the optimizer's lr to `floor`."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup: int, total: int, floor: float):
        peak = optimizer.param_groups[0]["lr"]

        def factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            p = min(1.0, (step - warmup) / max(1, total - warmup))
            return (floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * p))) / peak

        super().__init__(optimizer, factor)


class BaseLightningModule(L.LightningModule):
    """Subclasses set `model`, `loss_fns` (nn.ModuleDict), `optim_cfg` and optionally
    `scheduler_cfg` (its `total` is injected from the trainer's step budget)."""

    scheduler_cfg: Any = None

    def setup(self, stage: str) -> None:
        for name in ("model", "loss_fns", "optim_cfg"):
            if not hasattr(self, name):
                raise AttributeError(f"{type(self).__name__} must set self.{name}")

    def configure_optimizers(self) -> Any:
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = build_from_cls_cfg(self.optim_cfg, params)
        if self.scheduler_cfg is None:
            return optimizer
        # the configured budget, not the trainer's estimate (a stop_epochs test run would shrink it)
        total = (
            self.trainer.max_steps
            if self.trainer.max_steps > 0
            else self.trainer.estimated_stepping_batches
        )
        scheduler = build_from_cls_cfg(self.scheduler_cfg, optimizer, total=total)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
