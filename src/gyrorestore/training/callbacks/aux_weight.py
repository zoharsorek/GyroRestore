"""019 §32 auditor rule: each anchor term weighs `share` of the image loss at the warm start."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import lightning as L
import torch


class AuxWeightCalibration(L.Callback):
    """Before training, set each anchor weight so w · mean(term) = share · mean(image_l1) over the
    first `batches` train batches at the warm-start weights; recorded in aux_weights.json."""

    def __init__(
        self, terms: Sequence[str] = ("table_l1",), share: float = 0.1, batches: int = 50
    ) -> None:
        """Set the rule.

        terms: anchor terms to calibrate.
        share: each anchor's target share of image_l1.
        batches: train batches averaged.
        """
        self.terms, self.share, self.batches = tuple(terms), share, batches
        self.weights: dict[str, float] | None = None

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.weights is None:  # a resume restores the warm start's weights instead
            means = calibrate(pl_module, trainer.train_dataloader, self.terms, self.batches)
            self.weights = {t: self.share * means["image_l1"] / means[t] for t in self.terms}
            record = {"share": self.share, "batches": self.batches, "means": means,
                      "weights": self.weights}  # fmt: skip
            Path(trainer.default_root_dir).mkdir(parents=True, exist_ok=True)
            (Path(trainer.default_root_dir) / "aux_weights.json").write_text(
                json.dumps(record, indent=1)
            )
        pl_module.loss_weights.update(self.weights)

    def state_dict(self) -> dict[str, Any]:
        return {"weights": self.weights}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.weights = state_dict["weights"]


@torch.no_grad()
def calibrate(
    module: L.LightningModule, loader: Iterable[Any], terms: Sequence[str], batches: int
) -> dict[str, float]:
    """Mean raw loss terms over the first batches of a loader.

    module: a ChainLightningModule (outputs, loss_fns["chain"]).
    loader: the train dataloader.
    terms: anchor terms; "image_l1" is always included.
    batches: batches to average.
    Returns: term -> mean value.
    """
    sums, n = {t: 0.0 for t in ("image_l1", *terms)}, 0
    for i, batch in enumerate(loader):
        if i == batches:
            break
        batch = module.transfer_batch_to_device(batch, module.device, 0)
        values = module.loss_fns["chain"](module.outputs(batch), batch)
        for t in sums:
            sums[t] += float(values[t])
        n += 1
    return {t: s / n for t, s in sums.items()}


class TableAnchorSwitch(L.Callback):
    """019 §32 user choice (c), pre-registered: the table_l1 weight goes to 0 (for the rest of the
    run) once the median live-vs-table gap exceeds `threshold` for `epochs` consecutive val
    epochs; recorded in table_anchor.json."""

    def __init__(self, threshold: float = 0.1, epochs: int = 2,
                 metric: str = "val/table_gap/median") -> None:  # fmt: skip
        """threshold: median relative gap; epochs: consecutive val epochs; metric: logged key."""
        self.threshold, self.epochs, self.metric = threshold, epochs, metric
        self.streak, self.off_at = 0, None

    def state_dict(self) -> dict[str, Any]:
        return {"streak": self.streak, "off_at": self.off_at}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.streak, self.off_at = state_dict["streak"], state_dict["off_at"]

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # a resume after the switch: keep it off (runs after AuxWeightCalibration, listed first)
        if self.off_at is not None:
            pl_module.loss_weights["table_l1"] = 0.0

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # after the module's epoch-end logging (callback epoch-end hooks run before it)
        gap = trainer.callback_metrics.get(self.metric)
        if gap is None or self.off_at is not None or trainer.sanity_checking:
            return
        self.streak = self.streak + 1 if float(gap) > self.threshold else 0
        if self.streak >= self.epochs:
            pl_module.loss_weights["table_l1"] = 0.0
            self.off_at = int(trainer.global_step)
            record = {"off_at_step": self.off_at, "gap": float(gap), "threshold": self.threshold}
            out = Path(trainer.default_root_dir) / "table_anchor.json"
            out.write_text(json.dumps(record, indent=1) + "\n")
            print("TABLE_ANCHOR_OFF", json.dumps(record), flush=True)
