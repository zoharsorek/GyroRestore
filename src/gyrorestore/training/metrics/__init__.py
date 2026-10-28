"""Metric builder: a list of {name, cls, params} entries, one torchmetrics.Metric each."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from torch import nn

from gyrorestore.training.factory import import_callable

STAGES = ("train", "val", "test")


def build_metrics(entries: Iterable[Mapping[str, Any]]) -> nn.ModuleDict:
    """One metric per entry.

    entries: [{"name", "cls", "params" (default {})}].
    Returns: ModuleDict name -> metric.
    """
    out = nn.ModuleDict()
    for entry in entries:
        out[entry["name"]] = import_callable(entry["cls"])(**dict(entry.get("params", {})))
    return out


class StageMetrics(nn.ModuleDict):
    """stage -> metric set, stored as "<stage>_metrics" ("train" would shadow nn.Module.train)."""

    def __getitem__(self, stage: str) -> nn.ModuleDict:
        return super().__getitem__(f"{stage}_metrics")


def build_stage_metrics(entries: Iterable[Mapping[str, Any]]) -> StageMetrics:
    """A separate metric set per stage, so train, val and test never share state.

    entries: as build_metrics.
    Returns: StageMetrics; metrics[stage] is that stage's ModuleDict name -> metric.
    """
    entries = list(entries)
    return StageMetrics({f"{stage}_metrics": build_metrics(entries) for stage in STAGES})
