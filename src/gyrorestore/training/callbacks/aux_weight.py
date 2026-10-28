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

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        means = calibrate(pl_module, trainer.train_dataloader, self.terms, self.batches)
        weights = {t: self.share * means["image_l1"] / means[t] for t in self.terms}
        pl_module.loss_weights.update(weights)
        record = {"share": self.share, "batches": self.batches, "means": means, "weights": weights}
        Path(trainer.default_root_dir).mkdir(parents=True, exist_ok=True)
        (Path(trainer.default_root_dir) / "aux_weights.json").write_text(
            json.dumps(record, indent=1)
        )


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
