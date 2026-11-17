"""019 §77p UnrolledLightningModule: current8 made trainable on the exact-gyro H.

gyrorestore.unrolled.Unrolled (8 HQS iterations, warm-started truncated CG, one shared DRUNet in
display gamma, per-iteration (ρ, σ) corrections that are 1 at init) with the colour DRUNet as its
initial prior. One loss, the task's: image_l1 to the sharp crop on support ∧ the central box.
val/psnr is display PSNR (current8's scoring convention) on the same region.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from ml_collections import ConfigDict
from torch import Tensor, nn

from gyrorestore.drunet import load_drunet
from gyrorestore.operator import MotionBlur
from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.losses.chain import masked_l1
from gyrorestore.unrolled import RobustHead, Unrolled


def build_model(cfg: ConfigDict, device: str | torch.device = "cpu") -> Unrolled:
    prior = load_drunet(Path(cfg.drunet.checkpoint), expected_sha256=cfg.drunet.sha256,
                        channels=3, device=torch.device(device)).requires_grad_(True)  # fmt: skip
    head = RobustHead() if cfg.get("robust", False) else None  # 019 §77r
    return Unrolled(prior, iterations=cfg.iterations, cg_steps=cfg.cg_steps, bound=cfg.bound,
                    rtol=cfg.rtol, gamma=True, robust_head=head)  # fmt: skip


def central_box(shape: tuple[int, int], inner: int) -> Tensor:
    box = torch.zeros(shape, dtype=torch.bool)
    top, left = (shape[0] - inner) // 2, (shape[1] - inner) // 2
    box[top : top + inner, left : left + inner] = True
    return box


def display_psnr(x: Tensor, ref: Tensor, mask: Tensor) -> Tensor:
    """examples/s77_e1.psnr(encode=True): 8-bit display gamma, channel-mean error on mask."""
    x, ref = (((v.clamp(0, 1) ** (1 / 2.2)) * 255).floor() / 255 for v in (x, ref))
    return 10 * torch.log10(1 / (x - ref).square().mean(0)[mask].mean())


class UnrolledLightningModule(BaseLightningModule):
    def __init__(self, config: ConfigDict) -> None:
        super().__init__()
        self.model = build_model(config.model)
        self.loss_fns = nn.ModuleDict()  # one task loss, masked_l1 (no module state)
        self.loss_weights = {"image_l1": 1.0}
        self.inner = config.model.loss_inner
        self.optim_cfg = config.training.optim
        self.scheduler_cfg = config.training.get("scheduler")

    def transfer_batch_to_device(self, batch: Any, device: Any, dataloader_idx: int) -> Any:
        # float64 poses → float32 first (MPS has no float64; the operator runs in float32 anyway)
        def move(v):
            return (v.float() if v.dtype == torch.float64 else v).to(device)

        return {k: move(v) if isinstance(v, Tensor) else v for k, v in batch.items()}

    def _step(self, batch: dict, stage: str) -> Tensor:
        op = MotionBlur(batch["h"].float(), batch["w"].float(), tuple(batch["y"].shape[-2:]),
                        cache_entries=50_000_000)  # fmt: skip
        mask = batch["mask"][None].expand_as(batch["y"]).float()
        out, converged = self.model(batch["y"], batch["sigma"], op, mask)
        region = batch["support"] & central_box(tuple(out.shape[-2:]), self.inner).to(out.device)
        terms = {"image_l1": masked_l1(out[None], batch["x"][None], region[None, None])}
        total = self.log_terms(terms, self.loss_weights, stage, 1)
        on_step = stage == "train"
        self.log(f"{stage}/psnr", display_psnr(out.detach(), batch["x"], region),
                 on_step=on_step, on_epoch=True, batch_size=1)  # fmt: skip
        self.log(f"{stage}/unconverged", float(sum(not c for c in converged)),
                 on_step=False, on_epoch=True, reduce_fx="sum", batch_size=1)  # fmt: skip
        for name, value in self.model.stats.items():  # §77r head: σ factor, k, w (collapse watch)
            self.log(f"{stage}/head/{name}", value, on_step=on_step, on_epoch=True, batch_size=1)
        return total

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._step(batch, "val")
