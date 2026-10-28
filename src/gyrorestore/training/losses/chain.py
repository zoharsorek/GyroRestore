"""019 §32 composite chain loss: image L1 through the chain, recipe MSE and table L1 anchors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn
from torch.nn import functional as F

from gyrorestore.predictor import interp_table
from gyrorestore.training.losses import check_weights

TERMS = ("image_l1", "recipe_mse", "table_l1")


class ChainLoss(nn.Module):
    """The terms its outputs allow; the weighted total is BaseLightningModule.log_terms'."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        """Validate the weights.

        weights: one weight per TERMS entry (0.0 switches a term off).
        """
        super().__init__()
        self.weights = check_weights(weights, TERMS)

    def forward(self, outputs: Mapping[str, Any], batch: Any) -> dict[str, Tensor]:
        """Each term whose prediction is in `outputs`.

        outputs: "recipe" (B×10), "params_h" ((log σ, log c) on H inputs), "x_hat" (B×3×S×S).
        batch: a ChainBatch (recipe labels, table_l1, sharp).
        Returns: term name -> scalar.
        """
        terms = {}
        if "x_hat" in outputs:
            terms["image_l1"] = F.l1_loss(outputs["x_hat"], batch.sharp)
        if "recipe" in outputs:
            terms["recipe_mse"] = (outputs["recipe"] - batch.recipe).square().mean()
        if "params_h" in outputs:
            log_sigma, log_c = outputs["params_h"]
            terms["table_l1"] = interp_table(batch.table_l1, log_sigma, log_c).mean()
        return terms
