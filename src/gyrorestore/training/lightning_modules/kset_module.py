"""019 §33 KernelSetLightningModule: RecipeNet (+ its t_d scale) → the weighted kernel set
→ PMA tokens → GyroDeblurNet's architecture (arm "B": the published weights frozen, the tokens as
zero-initialised add-ons; arm "A": the same architecture from scratch). One loss, per task:
image_l1 + w·(recipe_mse + td_nll), w calibrated on recipe_mse only (AuxWeightCalibration)."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import torch
from ml_collections import ConfigDict
from torch import Tensor, nn
from torch.nn import functional as F

from gyrorestore import gyrodeblur, kernel_set
from gyrorestore.recipe_head import FIELDS
from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.losses.chain import masked_l1
from gyrorestore.training.metrics import build_stage_metrics

ARMS = ("A", "B", "C", "D")  # §34 C: RecipeNet → native field → frozen GDN; D: + PMA ΔV on it


class KernelSetLoss(nn.Module):
    """image_l1 on the loss mask; recipe_mse = Σ of the 9 non-t_d fields' MSE / 10; td_nll =
    (½(e/ŝ)² + log ŝ) / 10 in SD units (one field's share; may be ≤ 0, so never calibrated)."""

    def forward(self, outputs: dict[str, Any], batch: Any) -> dict[str, Tensor]:
        err = outputs["recipe"] - batch.recipe
        s = outputs["scale"]
        return {
            "image_l1": masked_l1(outputs["x_hat"], batch.sharp, outputs["loss_mask"]),
            "recipe_mse": err[:, 1:].square().sum(1).mean() / 10,
            "td_nll": (0.5 * (err[:, 0] / s).square() + s.log()).mean() / 10,
        }


class KernelSetModel(nn.Module):
    def __init__(self, cfg: ConfigDict) -> None:
        super().__init__()
        self.arm = cfg.arm
        if self.arm not in ARMS:
            raise ValueError(f"model.arm {self.arm!r} not in {ARMS}")
        torch.manual_seed(cfg.get("init_seed", 0))
        self.recipe = kernel_set.UncertainRecipeHead(**dict(cfg.recipe))
        self.set_build_s = 0.0
        if self.arm in ("C", "D"):  # the published network frozen; its native field is learned
            self.backbone = gyrodeblur.load_network(cfg.gdn_checkpoint).eval().requires_grad_(False)
            self.drop_ois = bool(cfg.get("drop_ois", True))  # 019 §34: OIS prior unmeasured
            if self.arm == "D":  # the PMA kernel set as a per-cell field correction ΔV (px)
                self.encoder = kernel_set.KernelSetEncoder(**dict(cfg.encoder))
                self.dv = nn.Conv2d(cfg.encoder.get("out", 64), 16, 1)
                nn.init.zeros_(self.dv.weight)
                nn.init.zeros_(self.dv.bias)
            return
        self.encoder = kernel_set.KernelSetEncoder(**dict(cfg.encoder))
        backbone = (
            gyrodeblur.load_network(cfg.gdn_checkpoint) if self.arm == "B" else gyrodeblur.network()
        )
        self.restorer = kernel_set.KernelSetRestorer(
            backbone, frozen=self.arm == "B", tokens=cfg.encoder.get("out", 64)
        )

    def train(self, mode: bool = True) -> KernelSetModel:
        super().train(mode)
        if self.arm in ("C", "D"):
            self.backbone.eval()  # frozen in eval mode, as arm B's backbone
        return self

    def forward(self, y: Tensor, field: Tensor | None, geometry: list, inputs_h: Tensor,
                sigma_n: Tensor, gyro: Tensor, labels: Tensor | None = None,
                alpha: Tensor | None = None, case: Tensor | None = None,
                box: Tensor | None = None) -> dict[str, Tensor]:  # fmt: skip
        """y: B×3×H×W (a window or the full frame, each geometry's box matching); field: arm B's
        B×16×H/2×W/2 (None in arm A); labels, alpha: the curriculum's blend (None: α = 1).
        Returns: recipe, scale, x_hat, mass."""
        recipe, raw = self.recipe.with_scale(inputs_h, sigma_n, gyro)
        scale = kernel_set.scale_from(raw)
        used = recipe
        if alpha is not None:
            a = alpha.to(recipe.dtype)[:, None]
            used = a * recipe + (1 - a) * labels  # curriculum: residual error × α
        shape = tuple(y.shape[-2:])
        tick = time.perf_counter()
        if self.arm in ("C", "D"):
            return self._native(y, geometry, recipe, scale, used, case, box, shape, tick)
        d, t, mass = [], [], []
        for i, g in enumerate(geometry):
            h, ti, mi = kernel_set.trajectory(g, used[i], scale[i])
            d.append(kernel_set.cell_sets(h, shape))
            t.append(ti)
            mass.append(mi)
        self.set_build_s = time.perf_counter() - tick  # CPU float64 builder (auditor S1)
        dev = y.device
        grid = (shape[0] // kernel_set.CELL, shape[1] // kernel_set.CELL)
        tokens = self.encoder(torch.stack(d).float().to(dev), torch.stack(t).float().to(dev),
                              torch.stack(mass).float().to(dev), grid)  # fmt: skip
        if field is None or self.arm == "A":
            field = y.new_zeros(len(y), 16, shape[0] // 2, shape[1] // 2)
        return {"recipe": recipe, "scale": scale, "x_hat": self.restorer(y, field, tokens),
                "mass": torch.stack(mass)}  # fmt: skip

    def _native(self, y, geometry, recipe, scale, used, case, box, shape, tick):
        """Arms C/D: each sample's native field from its corrected rates (CPU float64 graph);
        D adds ΔV from the PMA tokens of the same corrected trajectory. case None: a real frame
        (no centre shift); box None: the full frame."""
        if self.drop_ois:  # the field ignores the OIS-gain output
            used = used.clone()
            used[:, FIELDS.index("log_ois")] = 0.0
        fields = []
        for i, g in enumerate(geometry):
            c = None if case is None else int(case[i])
            top, left = (0, 0) if box is None else (int(box[i][0]), int(box[i][1]))
            fields.append(kernel_set.native_field(g, c, top, left, shape, used[i]))
        f = torch.stack(fields).to(y.device)
        out = {"recipe": recipe, "scale": scale}
        if self.arm == "D":
            d, t, mass = [], [], []
            for i, g in enumerate(geometry):
                h, ti, mi = kernel_set.trajectory(g, used[i], scale[i])
                d.append(kernel_set.cell_sets(h, shape))
                t.append(ti)
                mass.append(mi)
            grid = (shape[0] // kernel_set.CELL, shape[1] // kernel_set.CELL)
            dev = y.device
            tokens = self.encoder(torch.stack(d).float().to(dev), torch.stack(t).float().to(dev),
                                  torch.stack(mass).float().to(dev), grid)  # fmt: skip
            up = F.interpolate(tokens, size=f.shape[-2:], mode="bilinear", align_corners=False)
            out["dv"] = self.dv(up)
            f = f + out["dv"]
        self.set_build_s = time.perf_counter() - tick
        return out | {"x_hat": self.backbone(y, f, f, 100)}


class KernelSetLightningModule(BaseLightningModule):
    """config.model: arm, recipe, encoder, gdn_checkpoint (arm B), init_seed."""

    def __init__(self, config: ConfigDict) -> None:
        super().__init__()
        self.config = config
        self.model = KernelSetModel(config.model)
        if self.model.arm == "B":  # pinned by the published checkpoint's SHA, refilled on load
            self.checkpoint_excluded = ("model.restorer.backbone.",)
        if self.model.arm in ("C", "D"):
            self.checkpoint_excluded = ("model.backbone.",)
        self.loss_fns = nn.ModuleDict({"chain": KernelSetLoss()})
        self.loss_weights = dict(config.loss.weights)
        self.metrics = build_stage_metrics(config.get("metrics", []))
        self.optim_cfg = config.training.optim
        self.scheduler_cfg = config.training.get("scheduler")
        self.coverage: list[Tensor] = []

    def transfer_batch_to_device(self, batch: Any, device: Any, dataloader_idx: int) -> Any:
        return replace(batch, poses=None).to(device)  # no crop operators: valid comes ready

    def on_train_start(self) -> None:
        """After AuxWeightCalibration: td_nll takes recipe_mse's calibrated weight (019 §33 B2)."""
        w = self.loss_weights["recipe_mse"]
        if not (w > 0 and torch.isfinite(torch.tensor(w))):
            raise RuntimeError(f"calibrated recipe_mse weight {w} is not positive and finite")
        self.loss_weights["td_nll"] = w

    def outputs(self, batch: Any) -> dict[str, Any]:
        out = self.model(batch.y, batch.field, batch.geometry, batch.inputs_h, batch.sigma_n,
                         batch.gyro, batch.recipe, batch.alpha, batch.case, batch.box)  # fmt: skip
        mask = batch.valid > 0
        if batch.tile_ok is not None:
            mask = mask & batch.tile_ok[:, None]
        return out | {"loss_mask": mask}

    def _step(self, batch: Any, stage: str) -> tuple[Tensor, dict[str, Any]]:
        out = self.outputs(batch)
        terms = self.loss_fns["chain"](out, batch)
        total = self.log_terms(terms, self.loss_weights, stage, len(batch))
        if not torch.isfinite(total):
            raise RuntimeError(f"{stage}: non-finite loss at step {self.global_step}")
        for metric in self.metrics[stage].values():
            metric.update(out, batch)
        if stage == "val":  # ŝ calibration (019 §33 B2): reported, never tuned
            e = (out["recipe"][:, 0] - batch.recipe[:, 0]).abs().detach()
            s = out["scale"].detach()
            self.coverage.append(torch.stack([e <= s, e <= 2 * s], 1).float().cpu())
            self.log("val/scale/mean", s.mean(), on_epoch=True, batch_size=len(batch))
        return total, out

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        self.log("train/alpha", batch.alpha.float().mean(), on_step=True, batch_size=len(batch))
        tick = time.perf_counter()
        total = self._step(batch, "train")[0]
        n = len(batch)
        self.log("train/time/set_build_s", self.model.set_build_s, on_step=True, batch_size=n)
        self.log("train/time/forward_s", time.perf_counter() - tick, on_step=True, batch_size=n)
        return total

    def validation_step(self, batch: Any, batch_idx: int) -> dict[str, Tensor]:
        total, out = self._step(batch, "val")
        return {"loss": total, "x_hat": out["x_hat"].detach()}

    def _log_metrics(self, stage: str) -> None:
        for name, metric in self.metrics[stage].items():
            if metric.update_count and getattr(metric, "n", 1):
                value = metric.compute()
                items = value.items() if isinstance(value, dict) else [(name, value)]
                for key, v in items:
                    self.log(f"{stage}/{key}", float(v))
            metric.reset()

    def on_train_epoch_end(self) -> None:
        self._log_metrics("train")
        if torch.cuda.is_available():  # auditor S3: batch size from the peak
            peak = torch.cuda.max_memory_allocated() / 2**30
            self.log("train/peak_gib", peak)
            print(f"PEAK_GIB {peak:.2f}", flush=True)

    def on_validation_epoch_end(self) -> None:
        self._log_metrics("val")
        if self.coverage:
            cov = torch.cat(self.coverage).mean(0)
            self.log("val/scale/coverage_1s", float(cov[0]))  # nominal 0.683
            self.log("val/scale/coverage_2s", float(cov[1]))  # nominal 0.954
            self.coverage = []
