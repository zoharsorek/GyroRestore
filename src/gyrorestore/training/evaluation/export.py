"""Export the chain module's heads in the formats the audited gate scripts load."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

# the gate scripts build RecipeHead() / ParamPredictor() with default arguments
DEFAULT_HEADS = ("recipe", "predictor")


def head_state(state: Mapping[str, Tensor], head: str) -> dict[str, Tensor]:
    """One head's weights with the "model.<head>." prefix removed.

    state: the LightningModule state_dict.
    head: "recipe", "predictor" or "refiner".
    Returns: the head's state_dict; raises if empty.
    """
    prefix = f"model.{head}."
    out = {k[len(prefix) :]: v.detach().cpu().clone() for k, v in state.items()
           if k.startswith(prefix)}  # fmt: skip
    if not out:
        raise KeyError(f"no {prefix}* weights to export")
    return out


def export_heads(state: Mapping[str, Tensor], model_cfg: Mapping, out: Path,
                 steps: int | None = None) -> dict[str, Path]:  # fmt: skip
    """recipe.pt and predictor.pt (plain state_dicts, as s31_recipe / s30_predictor / s31_eval
    load them) and refiner/last.pt (r27_refiner's {"state", "arm", "arch", "steps"} record).

    state: the selected module's state_dict.
    model_cfg: config.model (the gate loaders need default recipe/predictor arguments).
    out: export directory.
    steps: the exported checkpoint's step, recorded in the refiner record.
    Returns: head -> file.
    """
    for head in DEFAULT_HEADS:
        args = dict(model_cfg[head])
        if head == "predictor":  # the loaders read recipe_dim from the state (fully joint)
            args.pop("recipe_dim", None)
        if args:
            raise ValueError(f"the gate scripts build {head} with defaults, config has {head} args")
    out = Path(out)
    (out / "refiner").mkdir(parents=True, exist_ok=True)
    files = {"recipe": out / "recipe.pt", "predictor": out / "predictor.pt",
             "refiner": out / "refiner" / "last.pt"}  # fmt: skip
    torch.save(head_state(state, "recipe"), files["recipe"])
    torch.save(head_state(state, "predictor"), files["predictor"])
    refiner = {f"head.{k}": v for k, v in head_state(state, "refiner").items()}  # r27 Refiner1
    arch = {
        k: tuple(v) if isinstance(v, list) else v for k, v in dict(model_cfg["refiner"]).items()
    }
    torch.save({"state": refiner, "arm": "refiner", "arch": arch, "steps": steps},
               files["refiner"])  # fmt: skip
    return files
