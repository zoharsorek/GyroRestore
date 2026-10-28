"""Loss builders: {name, cls, weight, params} entries, and weight checks for composite losses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from torch import nn

from gyrorestore.training.factory import import_callable


def build_losses(entries: Iterable[Mapping[str, Any]]) -> tuple[nn.ModuleDict, dict[str, float]]:
    """One nn.Module per entry, with its weight.

    entries: [{"name", "cls", "weight" (default 1.0), "params" (default {})}].
    Returns: (ModuleDict name -> loss, dict name -> weight).
    """
    fns, weights = nn.ModuleDict(), {}
    for entry in entries:
        name = entry["name"]
        if name in fns:
            raise ValueError(f"duplicate loss name {name!r}")
        fns[name] = import_callable(entry["cls"])(**dict(entry.get("params", {})))
        weights[name] = float(entry.get("weight", 1.0))
    return fns, weights


def check_weights(weights: Mapping[str, float], terms: Iterable[str]) -> dict[str, float]:
    """Every term needs an explicit weight and every weight must name a term (a typo is an error,
    never a silently disabled term).

    weights: configured weights.
    terms: the loss's term names.
    Returns: the weights as floats.
    """
    known, given = set(terms), set(weights)
    if unknown := given - known:
        raise ValueError(
            f"loss weights name unknown terms {sorted(unknown)}; known {sorted(known)}"
        )
    if missing := known - given:
        raise ValueError(
            f"loss terms without a weight {sorted(missing)} (use 0.0 to switch one off)"
        )
    return {k: float(v) for k, v in weights.items()}
