"""019 §32 chain metrics; each takes (outputs, batch) and skips batches without its inputs.
Accumulators are float32 (MPS has no float64; logged values only: gates use the pinned scripts)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor
from torchmetrics import Metric

from gyrorestore.predictor import GRID_C, GRID_SIGMA
from gyrorestore.recipe_head import FIELDS


def _psnr(x: Tensor, ref: Tensor) -> Tensor:
    mse = (x.clamp(0, 1) - ref).square().flatten(1).mean(1)
    return 10 * torch.log10(1 / mse.clamp_min(1e-12))


class VarianceExplained(Metric):
    """Per recipe field, 1 − MSE / Var of the SD-normalised labels (0 = the identity recipe)."""

    def __init__(self) -> None:
        super().__init__()
        for name in ("sq_err", "total", "total_sq"):
            self.add_state(name, torch.zeros(len(FIELDS), dtype=torch.float32), "sum")
        self.add_state("n", torch.zeros((), dtype=torch.float32), "sum")

    def update(self, outputs: Mapping[str, Any], batch: Any) -> None:
        """outputs: "recipe" B×10; batch: recipe labels B×10."""
        if "recipe" not in outputs:
            return
        p, t = outputs["recipe"].detach().float(), batch.recipe.float()
        self.sq_err += (p - t).square().sum(0)
        self.total += t.sum(0)
        self.total_sq += t.square().sum(0)
        self.n += len(t)

    def compute(self) -> dict[str, Tensor]:
        """Returns: "explained/<field>" -> share of variance explained."""
        var = (self.total_sq / self.n - (self.total / self.n) ** 2).clamp_min(1e-12)
        share = 1 - self.sq_err / self.n / var
        return {f"explained/{f}": share[i] for i, f in enumerate(FIELDS)}


class ParamStats(Metric):
    """Mean σ and c, the share within 1 % of each grid clamp, and the share with c < 0.05."""

    def __init__(self, key: str = "params_h") -> None:
        """key: the outputs entry holding (log σ, log c)."""
        super().__init__()
        self.key = key
        for name in ("sigma", "c", "sigma_low", "sigma_high", "c_low", "c_high", "c_below"):
            self.add_state(name, torch.zeros((), dtype=torch.float32), "sum")
        self.add_state("n", torch.zeros((), dtype=torch.float32), "sum")

    def update(self, outputs: Mapping[str, Any], batch: Any) -> None:
        """outputs: (log σ ×1/255, log c) under `key`; batch: unused."""
        if self.key not in outputs:
            return
        sigma, c = (t.detach().float().exp() for t in outputs[self.key])
        self.sigma += sigma.sum()
        self.c += c.sum()
        self.sigma_low += (sigma <= GRID_SIGMA[0] * 1.01).sum()
        self.sigma_high += (sigma >= GRID_SIGMA[-1] * 0.99).sum()
        self.c_low += (c <= GRID_C[0] * 1.01).sum()
        self.c_high += (c >= GRID_C[-1] * 0.99).sum()
        self.c_below += (c < 0.05).sum()
        self.n += len(c)

    def compute(self) -> dict[str, Tensor]:
        """Returns: means and shares, keyed "<key>/<stat>"."""
        stats = ("sigma", "c", "sigma_low", "sigma_high", "c_low", "c_high", "c_below")
        return {f"{self.key}/{s}": getattr(self, s) / self.n for s in stats}


class PSNR(Metric):
    """Mean per-sample PSNR of the refined crop vs sharp (images in [0, 1])."""

    def __init__(self) -> None:
        super().__init__()
        self.add_state("total", torch.zeros((), dtype=torch.float32), "sum")
        self.add_state("n", torch.zeros((), dtype=torch.float32), "sum")

    def update(self, outputs: Mapping[str, Any], batch: Any) -> None:
        """outputs: "x_hat"; batch: sharp."""
        if "x_hat" not in outputs:
            return
        self.total += _psnr(outputs["x_hat"].detach(), batch.sharp).float().sum()
        self.n += len(batch.sharp)

    def compute(self) -> Tensor:
        """Returns: mean PSNR in dB."""
        return self.total / self.n


class PSNRGain(Metric):
    """Mean per-sample PSNR of the refined crop minus that of its base z1."""

    def __init__(self) -> None:
        super().__init__()
        self.add_state("total", torch.zeros((), dtype=torch.float32), "sum")
        self.add_state("n", torch.zeros((), dtype=torch.float32), "sum")

    def update(self, outputs: Mapping[str, Any], batch: Any) -> None:
        """outputs: "x_hat" and "z1"; batch: sharp."""
        if "x_hat" not in outputs or "z1" not in outputs:
            return
        gain = _psnr(outputs["x_hat"].detach(), batch.sharp) - _psnr(outputs["z1"], batch.sharp)
        self.total += gain.float().sum()
        self.n += len(batch.sharp)

    def compute(self) -> Tensor:
        """Returns: mean gain in dB."""
        return self.total / self.n


class TableGap(Metric):
    """Per sample |L1(z1, sharp) − table L1 at the predicted (σ, c)| / table: how far the (σ, c)
    table (scored on the frozen-RecipeNet operator) is from the live solve; the median drives the
    pre-registered table_l1 switch-off (019 §32 user choice (c))."""

    def __init__(self) -> None:
        super().__init__()
        self.add_state("gaps", [], "cat")
        self.add_state("n", torch.zeros((), dtype=torch.float32), "sum")

    def update(self, outputs: Mapping[str, Any], batch: Any) -> None:
        """outputs: "z1", "params_h"; batch: sharp, table_l1."""
        if "z1" not in outputs or "params_h" not in outputs or batch.table_l1 is None:
            return
        from gyrorestore.predictor import interp_table

        log_sigma, log_c = (t.detach() for t in outputs["params_h"])
        table = interp_table(batch.table_l1, log_sigma, log_c).detach().float()
        live = (outputs["z1"].detach() - batch.sharp).abs().flatten(1).mean(1).float()
        self.gaps.append((live - table).abs() / table.clamp_min(1e-12))
        self.n += len(table)

    def compute(self) -> dict[str, Tensor]:
        """Returns: "table_gap/median", "table_gap/mean"."""
        gaps = torch.cat(self.gaps) if isinstance(self.gaps, list) else self.gaps
        return {"table_gap/median": gaps.median(), "table_gap/mean": gaps.mean()}


class PoseError(Metric):
    """Mean |sampled coordinate| error (px, 9×9 grid over the crop) of the live H′ vs the
    true-corrected H′ (hprime.poses at the true labels): the pre-registered recipe guard."""

    def __init__(self) -> None:
        super().__init__()
        self.add_state("total", torch.zeros((), dtype=torch.float32), "sum")
        self.add_state("n", torch.zeros((), dtype=torch.float32), "sum")

    def update(self, outputs: Mapping[str, Any], batch: Any) -> None:
        """outputs: "recipe"; batch: geometry, recipe labels."""
        if "recipe" not in outputs or getattr(batch, "geometry", None) is None:
            return
        from gyrorestore import hprime

        with torch.no_grad():
            for g, pred, truth in zip(batch.geometry, outputs["recipe"], batch.recipe, strict=True):
                live = hprime.sampled(hprime.poses(g, pred.detach())[0])
                true = hprime.sampled(hprime.poses(g, truth)[0])
                self.total += float((live - true).norm(dim=1).mean())
                self.n += 1

    def compute(self) -> Tensor:
        """Returns: mean pose error in px."""
        return self.total / self.n
