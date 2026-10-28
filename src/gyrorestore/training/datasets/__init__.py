"""Dataset builder: config.data.<stage> = {cls, params, batch_size, shuffle}."""

from __future__ import annotations

from typing import Any

from torch.utils.data import Dataset

from gyrorestore.training.factory import import_callable

STAGES = ("train", "val", "test")


def build_datasets(config: Any) -> dict[str, Dataset]:
    """One dataset per declared stage.

    config: the experiment config.
    Returns: stage -> dataset, for the stages config.data declares with a "cls".
    """
    out = {}
    for stage in STAGES:
        spec = config.data.get(stage)
        if spec is not None and spec.get("cls"):
            out[stage] = import_callable(spec["cls"])(**dict(spec.get("params", {})))
    return out
