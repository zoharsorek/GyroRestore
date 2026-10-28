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


def build_stage_metrics(entries: Iterable[Mapping[str, Any]]) -> nn.ModuleDict:
    """A separate metric set per stage, so train, val and test never share state.

    entries: as build_metrics.
    Returns: ModuleDict stage -> ModuleDict name -> metric.
    """
    entries = list(entries)
    return nn.ModuleDict({stage: build_metrics(entries) for stage in STAGES})
