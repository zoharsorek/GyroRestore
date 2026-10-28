"""Base LightningModule: config-built optimizer and scheduler, loss-term logging."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import lightning as L
import torch
from torch import Tensor, nn

from gyrorestore.training.factory import build_from_cls_cfg, import_callable

import_cls = import_callable  # §16 name, kept for the existing refiner module

__all__ = ["BaseLightningModule", "WarmupCosine", "build_from_cls_cfg", "param_groups"]


class WarmupCosine(torch.optim.lr_scheduler.LambdaLR):
    """Linear warm-up for `warmup` steps, then cosine from each group's lr to `floor` (absolute)."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup: int, total: int, floor: float):
        peaks = [g["lr"] for g in optimizer.param_groups]

        def factor(peak: float):
            def f(step: int) -> float:
                if step < warmup:
                    return (step + 1) / warmup
                p = min(1.0, (step - warmup) / max(1, total - warmup))
                return (floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * p))) / peak

            return f

        super().__init__(optimizer, [factor(p) for p in peaks])


def param_groups(module: nn.Module, specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Trainable parameters split by name prefix; the first spec claiming a parameter wins.

    module: the LightningModule (names start with "model.").
    specs: [{"modules": ("model.predictor", ...), **overrides}]; empty "modules" = the rest.
    Returns: optimizer param groups. Raises if a trainable parameter is claimed by no spec.
    """
    groups: list[dict[str, Any]] = [
        {"params": [], **{k: v for k, v in s.items() if k != "modules"}} for s in specs
    ]
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        for spec, group in zip(specs, groups, strict=True):
            prefixes = tuple(spec.get("modules", ()))
            if not prefixes or name.startswith(prefixes):
                group["params"].append(p)
                break
        else:
            raise ValueError(f"trainable parameter {name} is in no param group")
    return [g for g in groups if g["params"]]


class BaseLightningModule(L.LightningModule, ABC):
    """Subclasses set `model`, `loss_fns` (nn.ModuleDict) and `optim_cfg`; `scheduler_cfg` optional.

    `optim_cfg` is {"cls": ..., **kwargs} with an optional "param_groups" list (see param_groups);
    `scheduler_cfg` gets `total` = the trainer's step budget.
    """

    model: nn.Module
    loss_fns: nn.ModuleDict
    optim_cfg: Any
    scheduler_cfg: Any = None
    _REQUIRED_ATTRS: tuple[str, ...] = ("model", "loss_fns", "optim_cfg")

    @abstractmethod
    def training_step(self, batch: Any, batch_idx: int) -> Tensor: ...

    def test_step(self, batch: Any, batch_idx: int) -> Any:
        return self.validation_step(batch, batch_idx)

    def setup(self, stage: str) -> None:
        missing = [a for a in self._REQUIRED_ATTRS if not hasattr(self, a)]
        if missing:
            raise AttributeError(f"{type(self).__name__} must set self.{', self.'.join(missing)}")

    def configure_optimizers(self) -> Any:
        cfg = dict(self.optim_cfg)
        specs = cfg.pop("param_groups", None)
        params = (
            param_groups(self, specs)
            if specs
            else [p for p in self.parameters() if p.requires_grad]
        )
        optimizer = build_from_cls_cfg(cfg, params)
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

    def log_terms(
        self, terms: Mapping[str, Tensor], weights: Mapping[str, float], stage: str, batch_size: int
    ) -> Tensor:
        """Log each term raw ({stage}/loss/{name}) and weighted ({stage}/loss_weighted/{name}).

        terms: raw loss terms, without "total".
        weights: the term weights (every term must have one).
        stage: "train", "val" or "test".
        batch_size: for epoch averaging.
        Returns: the weighted total, also logged as {stage}/loss/total.
        """
        on_step = stage == "train"
        total = torch.zeros((), device=self.device)
        for name, value in terms.items():
            weighted = weights[name] * value
            self.log(
                f"{stage}/loss/{name}", value, on_step=on_step, on_epoch=True, batch_size=batch_size
            )
            self.log(
                f"{stage}/loss_weighted/{name}",
                weighted,
                on_step=on_step,
                on_epoch=True,
                batch_size=batch_size,
            )
            total = total + weighted
        self.log(
            f"{stage}/loss/total",
            total,
            on_step=on_step,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        return total
