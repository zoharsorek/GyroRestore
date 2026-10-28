"""Merge per-head run-1 checkpoints into one warm start for the §32 joint run."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor


def merge_heads(paths: Mapping[str, str | Path]) -> dict[str, Tensor]:
    """Each head's weights from its own checkpoint ("model.<head>." keys only).

    paths: head name ("recipe", "predictor", "refiner") -> Lightning checkpoint path.
    Returns: a state_dict with exactly those heads' keys; raises if a checkpoint lacks its head.
    """
    merged: dict[str, Tensor] = {}
    for head, path in paths.items():
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        prefix = f"model.{head}."
        part = {k: v for k, v in state.items() if k.startswith(prefix)}
        if not part:
            raise KeyError(f"{path} has no {prefix}* weights")
        merged |= part
    return merged


def write_merged(paths: Mapping[str, str | Path], out: str | Path) -> Path:
    """merge_heads written as a checkpoint the runner's --ckpt warm start reads.

    paths: as merge_heads.
    out: output path.
    Returns: out.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": merge_heads(paths), "sources": {k: str(v) for k, v in paths.items()}},
               out)  # fmt: skip
    return out
