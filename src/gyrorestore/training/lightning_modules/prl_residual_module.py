"""019 §77ab PrlResidualLightningModule: gyrorestore.prl_residual.PrlResidual (PRL + learned
residual + frozen pretrained DRUNet); only the residual head trains. The PRL solves carry no
gradient, so each stage's output gets its own image loss (deep supervision; otherwise only the
last stage's residual would learn): image_l1 = Σ_k w_k L1_k to the sharp crop on support ∧ the
central box, w_k ∝ k (auditor: early high-σ stages are DPIR intermediates, the final dominates).
val/psnr is the final stage's display PSNR on the same region.

019 §77ac: `model.train_prior` with no `model.head` fine-tunes the DRUNet instead (same chain,
same loss); val/prior_drift = ‖θ − θ0‖/‖θ0‖ (auditor: reported if > 10% at the first val).
"""

from __future__ import annotations

from pathlib import Path

import torch
from ml_collections import ConfigDict
from torch import Tensor, nn

from gyrorestore.drunet import load_drunet
from gyrorestore.operator import MotionBlur
from gyrorestore.prl_residual import PrlResidual
from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.lightning_modules.unrolled_module import (
    UnrolledLightningModule,
    central_box,
    display_psnr,
)
from gyrorestore.training.losses.chain import masked_l1


class PrlResidualLightningModule(BaseLightningModule):
    transfer_batch_to_device = UnrolledLightningModule.transfer_batch_to_device

    def __init__(self, config: ConfigDict) -> None:
        super().__init__()
        cfg = config.model
        prior = load_drunet(Path(cfg.drunet.checkpoint), expected_sha256=cfg.drunet.sha256,
                            channels=3, device=torch.device("cpu"))  # fmt: skip
        head = dict(cfg.head) if cfg.get("head") is not None else None
        self.model = PrlResidual(prior, head, train_prior=cfg.get("train_prior", False),
                                 scale=tuple(cfg.get("scale", (1.0, 0.0, 1.0))))  # fmt: skip
        if self.model.head is None:  # θ0, for the drift watch (not saved in checkpoints)
            flat = torch.cat([p.detach().flatten() for p in prior.parameters()])
            self.register_buffer("theta0", flat, persistent=False)
        self.loss_fns = nn.ModuleDict()
        self.loss_weights = {"image_l1": 1.0}
        self.inner = cfg.loss_inner
        self.optim_cfg = config.training.optim
        self.scheduler_cfg = config.training.get("scheduler")

    def _step(self, batch: dict, stage: str) -> Tensor:
        op = MotionBlur(batch["h"].float(), batch["w"].float(), tuple(batch["y"].shape[-2:]),
                        cache_entries=50_000_000)  # fmt: skip
        outs, iters, ratios = self.model(batch["y"], op, batch["mask"], batch["sigma"])
        region = batch["support"] & central_box(tuple(outs[-1].shape[-2:]), self.inner).to(
            outs[-1].device
        )
        x = batch["x"][None]
        terms = torch.stack([masked_l1(v[None], x, region[None, None]) for v in outs])
        weights = torch.arange(1, len(outs) + 1, dtype=terms.dtype, device=terms.device)
        loss = (terms * weights / weights.sum()).sum()
        total = self.log_terms({"image_l1": loss}, self.loss_weights, stage, 1)
        kw = dict(on_step=stage == "train", on_epoch=True, batch_size=1)
        self.log(f"{stage}/psnr", display_psnr(outs[-1].detach(), batch["x"], region), **kw)
        self.log(f"{stage}/prl_iters", float(sum(iters)), **kw)
        for k, (ratio, r_abs) in enumerate(ratios, 1):  # collapse: median final ratio < 1% (AB2)
            self.log(f"{stage}/r_ratio/{k}", ratio, on_step=False, on_epoch=True, batch_size=1)
            self.log(f"{stage}/r_abs/{k}", r_abs, on_step=False, on_epoch=True, batch_size=1)
        if stage == "val":  # per crop: the median ratio and dark-crop harm are read from these
            self.log(f"val/psnr_case/{batch['case']}", display_psnr(outs[-1].detach(), batch["x"],
                     region), on_step=False, on_epoch=True, batch_size=1)  # fmt: skip
            if ratios:
                self.log(f"val/r_ratio_case/{batch['case']}", ratios[-1][0], on_step=False,
                         on_epoch=True, batch_size=1)  # fmt: skip
        return total

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "val")

    def on_validation_epoch_end(self) -> None:
        if self.model.head is None:
            flat = torch.cat([p.detach().flatten() for p in self.model.prior.parameters()])
            drift = (flat - self.theta0).norm() / self.theta0.norm()
            self.log("val/prior_drift", float(drift), batch_size=1)
