#!/usr/bin/env python3
"""019 §31 chain (one function for S, V1 and R20): RecipeNet → H′ → 1-step early stop + inputs on H′
→ parameter predictor (σ, c) → the frozen 1-stage pipeline (restore_pnp via gamma_wrap.dpir) →
refiner. Every block may be absent (None): RecipeNet off = H, predictor off = `fixed` (σ, c),
refiner off = z1. Arms are cumulative: e1 | recipe | predictor | full.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from gamma_wrap import FLOOR  # noqa: E402
from s30_table import inputs_of  # noqa: E402

from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.recipe_head import to_correction  # noqa: E402


def frame(y, light, op, dru):
    """The 1-step early stop on op and the predictor/RecipeNet inputs it implies."""
    support = op.mask.cpu().numpy() & ~light
    z, _, s0, _ = r27.e1_solve(y, op, support, dru)
    f = SimpleNamespace(y=y, op=op, s0=s0, light=light, support=support)
    sigma_n = max(blind_sigma(y.permute(1, 2, 0).cpu().numpy(), support), FLOOR)
    return f, z, inputs_of(f).float()[None], torch.tensor([sigma_n])


@torch.no_grad()
def chain(y, light, build_op, gyro, dru, recipe=None, predictor=None, fixed=(49, 1.0),
          refiner=None):  # fmt: skip
    """y 3×H×W linear; light H×W bool; build_op(corr or None) → MotionBlur; gyro 3×64 (camera-frame
    model rates). Returns ({arm: image}, info)."""
    device = y.device
    f, z, maps, sigma_n = frame(y, light, build_op(None), dru)
    out, info = {"e1": z}, {"corr": None}
    if recipe is not None:
        g = torch.as_tensor(gyro, dtype=torch.float32)[None]
        corr = to_correction(recipe(maps.to(device), sigma_n.to(device), g.to(device))[0].cpu())
        f, z, maps, sigma_n = frame(y, light, build_op(corr), dru)
        out["recipe"], info["corr"] = z, corr
    if predictor is not None:
        ls, lc = predictor(maps.to(device), sigma_n.to(device))
        sigma, c = float(ls.exp()), float(lc.exp().clamp(max=1.0))
    else:
        sigma, c = fixed
    z1, _, s1, sigma_u = r27.e1_solve(y, f.op, f.support, dru, sigma, c)
    out["predictor"] = z1
    info |= {"sigma255": sigma, "c": c, "sigma_n": float(sigma_n)}
    if refiner is not None:
        r1 = f.op.adjoint(f.op.forward(s1) - y)
        b = {"s1": s1[None], "z1": z1[None], "r1": r1[None],
             "light": torch.from_numpy(light)[None, None].float().to(device),
             "valid": f.op.mask[None, None].float().to(device)}  # fmt: skip
        out["full"] = refiner(b)[0]
    info["op"], info["s1"], info["sigma_u"] = f.op, s1, r27.scalar_sigma_u(s1, sigma_u)
    return out, info
