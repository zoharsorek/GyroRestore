"""019 §32 composite chain loss: image L1 through the chain, recipe MSE and table L1 anchors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn
from torch.nn import functional as F

from gyrorestore.predictor import interp_table
from gyrorestore.training.losses import check_weights

TERMS = ("image_l1", "recipe_mse", "table_l1")


def masked_l1(x: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """The batch-pooled mean |x − target| over every masked pixel (all channels): a window that
    keeps few pixels (e.g. under the GT-side tile mask) weighs by its pixels, not as a whole
    frame (019 §32, auditor 1 Nov; was a per-sample mean).

    x, target: B×C×H×W. mask: B×1×H×W, 0/1.
    Returns: scalar.
    """
    m = mask.to(x.dtype)
    return ((x - target).abs() * m).sum() / (m.sum() * x.shape[1]).clamp_min(1)


class ChainLoss(nn.Module):
    """The terms its outputs allow; the weighted total is BaseLightningModule.log_terms'."""

    def __init__(self, weights: Mapping[str, float], tables: bool = True) -> None:
        """Validate the weights.

        weights: one weight per TERMS entry (0.0 switches a term off).
        tables: the table_l1 term exists (False: the §32 task-level run; a batch carrying a
            table then fails closed instead of silently switching the term back on).
        """
        super().__init__()
        self.weights = check_weights(weights, TERMS)
        self.tables = tables

    def forward(self, outputs: Mapping[str, Any], batch: Any) -> dict[str, Tensor]:
        """Each term whose prediction is in `outputs`.

        outputs: "recipe" (B×10), "params_h" ((log σ, log c) on H inputs), "x_hat" (B×3×S×S).
        batch: a ChainBatch (recipe labels, table_l1, sharp).
        Returns: term name -> scalar.
        """
        terms = {}
        if "x_hat" in outputs and outputs.get("loss_mask") is not None:
            terms["image_l1"] = masked_l1(outputs["x_hat"], batch.sharp, outputs["loss_mask"])
        elif "x_hat" in outputs:
            terms["image_l1"] = F.l1_loss(outputs["x_hat"], batch.sharp)
        if "recipe" in outputs:
            terms["recipe_mse"] = (outputs["recipe"] - batch.recipe).square().mean()
        if not self.tables and getattr(batch, "table_l1", None) is not None:
            raise ValueError("a batch carries table_l1 but this config has no table term")
        if "params_h" in outputs and self.tables:
            log_sigma, log_c = outputs["params_h"]
            terms["table_l1"] = interp_table(batch.table_l1, log_sigma, log_c).mean()
        return terms
