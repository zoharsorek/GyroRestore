#!/usr/bin/env python3
"""019 §32 H′ records (auditor decision (c)): the frozen run-1 RecipeNet's corrected operator,
computed ONCE per Phase A record, so the joint image path trains on what the chain will see.

Per record of `{split}_NNN.pt`: correction from RecipeNet (inputs on H, σ_n, gyro); the full frame
rebuilt on H′; the ×4 maps on H′; the crop operator on H′ at the record's box; σ_n and the σ_u
quantiles on H′. Written as `{split}_NNN_hp.pt` beside it (SHA sidecar via head_cache.write).

    python examples/s32_hprime.py --data DIR --split train --recipe CKPT|identity [--part i/n]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
import s30_table as tab  # noqa: E402
from head_cache import valid, write  # noqa: E402
from r30_trust import drunet_on  # noqa: E402
from s_fair_eval import stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402
from gyrorestore.drunet import sigma_u_quantiles  # noqa: E402
from gyrorestore.recipe_head import RecipeHead, to_correction  # noqa: E402

PREFIX = "model.recipe."  # the RecipeHead inside ChainModel's Lightning checkpoint


def load_recipe(ckpt: str) -> RecipeHead | None:
    """A frozen RecipeHead from a plain state_dict or a Lightning checkpoint; None for "identity".

    ckpt: path, or "identity" (gate R failed: no correction).
    Returns: the model in eval mode, or None.
    """
    if ckpt == "identity":
        return None
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    if any(k.startswith(PREFIX) for k in state):
        state = {k[len(PREFIX) :]: v for k, v in state.items() if k.startswith(PREFIX)}
    model = RecipeHead()
    model.load_state_dict(state)
    return model.eval()


def correction(model: RecipeHead | None, row: dict[str, Any]) -> dict[str, Any]:
    """RecipeNet's physical correction for one record (zero for the identity).

    model: the frozen RecipeHead, or None.
    row: a Phase A record (inputs on H, sigma_n, gyro).
    Returns: the correction dict (perturb.corrected's keys).
    """
    if model is None:
        return perturb.no_correction()
    with torch.no_grad():
        out = model(row["inputs"].float()[None], torch.tensor([float(row["sigma_n"])]),
                    torch.as_tensor(row["gyro"]).float()[None])  # fmt: skip
    return to_correction(out[0])


def is_zero(corr: dict[str, Any]) -> bool:
    return all(float(v) == 0 for x in corr.values() for v in (x if isinstance(x, tuple) else (x,)))


def hprime_record(row: dict[str, Any], corr: dict[str, Any], dru: torch.nn.Module, ctx: tuple,
                  device: torch.device) -> dict[str, Any]:  # fmt: skip
    """The H′ companion of one record.

    row: the Phase A record (case, draw, box; crop keys optional).
    corr: RecipeNet's correction; all-zero means H′ = H exactly (no re-composition round-off).
    dru: DRUNet for the 1-step early stop on H′.
    ctx: (starts, st, mats).
    device: compute device.
    Returns: {case, draw, corr, inputs_hp, sigma_n_hp, sigma_u_q_hp, crop poses and support on H′}.
    """
    starts, st, mats = ctx
    case, draw = row["case"], row["draw"]

    def op_fn(c: int, p: perturb.Perturbation):
        q = p if is_zero(corr) else perturb.corrected(p, corr)
        return r27.operator(c, q, starts, st, draw, device)

    f = tab.frame_case(case, draw, dru, starts, st, mats, device, op_fn)
    out = {"case": case, "draw": draw, "corr": corr, "inputs_hp": tab.inputs_of(f),
           "sigma_n_hp": f.sigma_n, "sigma_u_q_hp": sigma_u_quantiles(f.s0).cpu()}  # fmt: skip
    if row.get("box") is not None:
        _, cop, cs, _, _ = tab.window_of(f, row["box"])
        out |= {"crop_homographies_hp": cop.homographies.float().cpu(),
                "crop_weights_hp": cop.weights.float().cpu(),
                "support_crop_hp": torch.from_numpy(cs)}  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", required=True, help="shard prefix, e.g. train, val, held")
    parser.add_argument("--recipe", required=True, help="RecipeHead checkpoint or 'identity'")
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    part, parts = map(int, args.part.split("/"))
    model, dru = load_recipe(args.recipe), drunet_on(device)
    starts, st = stream(ROOT)
    ctx = (starts, st, rsblur.matrices())
    shards = sorted(p for p in args.data.glob(f"{args.split}_[0-9][0-9][0-9].pt"))
    for i, shard in enumerate(shards):
        out = shard.with_name(shard.stem + "_hp.pt")
        if i % parts != part or valid(out):
            continue
        rows = torch.load(shard, weights_only=False)
        write([hprime_record(r, correction(model, r), dru, ctx, device) for r in rows], out)
        print("SHARD", out.name, len(rows), flush=True)
    print("HPRIME_DONE", flush=True)


if __name__ == "__main__":
    main()
