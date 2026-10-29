#!/usr/bin/env python3
"""019 §31 chain (one function for S, V1 and R20): RecipeNet → H′ → 1-step early stop + inputs on H′
→ parameter predictor (σ, c) → the frozen 1-stage pipeline (restore_pnp via gamma_wrap.dpir) →
refiner. Every block may be absent (None): RecipeNet off = H, predictor off = `fixed` (σ, c),
refiner off = z1. Arms are cumulative: e1 | recipe | predictor | full.

Refiner samples on the adopted chain, in make_sample_e1's record format, so `r27_refiner.py train
--base e1 --arm refiner --data DIR` and `r27_refiner.py gate` read them unchanged:

    python examples/s31_chain.py samples --split train --frames 150 --out DIR \
        --recipe CKPT|none --predictor CKPT|none [--fixed 49,1] [--part i/n] [--limit L]
"""

import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from gamma_wrap import FLOOR  # noqa: E402
from head_cache import valid, write  # noqa: E402
from s30_table import gyro_of, inputs_of  # noqa: E402
from s_fair_eval import SHAPE, light_y, stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.pnp import blind_sigma  # noqa: E402
from gyrorestore.predictor import ParamPredictor  # noqa: E402
from gyrorestore.recipe_head import RecipeHead, to_correction  # noqa: E402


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
    out, info, raw, maps_h, sigma_h = {"e1": z}, {"corr": None}, None, maps, sigma_n
    if recipe is not None:
        g = torch.as_tensor(gyro, dtype=torch.float32)[None]
        raw = recipe(maps.to(device), sigma_n.to(device), g.to(device))
        corr = to_correction(raw[0].cpu())
        f, z, maps, sigma_n = frame(y, light, build_op(corr), dru)
        out["recipe"], info["corr"] = z, corr
    if predictor is not None and getattr(predictor, "recipe", None) is not None:
        # 019 §32 fully joint (user choice (a)): trained on the H maps + RecipeNet's outputs
        if raw is None:
            raise ValueError("a recipe-conditioned predictor needs RecipeNet")
        ls, lc = predictor(maps_h.to(device), sigma_h.to(device), raw)
        sigma, c = float(ls.exp()), float(lc.exp().clamp(max=1.0))
    elif predictor is not None:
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


def make_sample_chain(case, draw, dru, starts, st, mats, device, recipe=None, predictor=None,
                      fixed=(49, 1.0)):  # fmt: skip
    """make_sample_e1's record on the chain: the r27 draw with dr (drawn last, so every other field
    is the e1 samples' draw), RecipeNet H′ → (σ, c) → the 1-stage pipeline; s1, z1, r1 on H′."""
    tick = time.perf_counter()
    p = perturb.sample(random.Random(f"r27-{case}-{draw}"), SHAPE[1], SHAPE[0], dr=True)
    noisy, ref = r27.observed(case, p, mats)
    light = light_y(noisy)
    y = noisy.permute(2, 0, 1).float().contiguous().to(device)

    def build(corr):
        q = p if corr is None else perturb.corrected(p, corr)
        return r27.operator(case, q, starts, st, draw, device)

    gyro = gyro_of(case, p, starts, st, draw)
    out, info = chain(y, light, build, gyro, dru, recipe, predictor, fixed)
    op, s1, z1 = info["op"], info["s1"], out["predictor"]
    with torch.no_grad():
        r1 = op.adjoint(op.forward(s1) - y)
    return {
        "case": case,
        "draw": draw,
        "clean": p == perturb.Perturbation(),
        "perturbation": asdict(p),
        "s1": s1.half().cpu(),
        "z1": z1.half().cpu(),
        "r1": r1.half().cpu(),
        "y": y.half().cpu(),
        "light": torch.from_numpy(light),
        "valid": op.mask.cpu(),
        "sigma_u": info["sigma_u"],
        "sharp": torch.from_numpy(ref),
        "base_psnr": gyroblur_metrics(z1.cpu(), ref)["psnr_db"],
        "sigma255": info["sigma255"],
        "c": info["c"],
        "corr": info["corr"],
        "seconds": time.perf_counter() - tick,
    }


def load_models(recipe, predictor, device):
    """CKPT paths or "none" → (RecipeHead | None, ParamPredictor | None), eval mode on device."""
    out = []
    for path, cls in ((recipe, RecipeHead), (predictor, ParamPredictor)):
        if path in (None, "none"):
            out.append(None)
            continue
        state = torch.load(path, weights_only=True)
        if cls is ParamPredictor:  # a fully joint predictor carries a recipe input layer
            model = ParamPredictor.from_state(state)
        else:
            model = cls()
            model.load_state_dict(state)
        out.append(model.eval().to(device))
    return out


def chain_ids(split: str) -> list[int]:
    """§32 decision 2: a split's committed chain-sample ids (train, val, held), SHA-checked."""
    import s32_chain_ids

    record = json.loads(s32_chain_ids.OUT.read_text())
    assert record["draws_note"] == s32_chain_ids.draws_note(r27.DRAWS), "chain-sample draws changed"
    assert s32_chain_ids.sha(record["ids"], record["draws_note"]) == record["sha256"], (
        "chain_sample_ids.json changed"
    )
    return record["ids"][split]


def samples(args):
    device = torch.device(args.device)
    ids = chain_ids(args.split)[: args.frames]
    work = [(c, d) for c in ids for d in range(r27.DRAWS)]
    shards = [work[i : i + r27.SHARD] for i in range(0, len(work), r27.SHARD)]
    part, parts = map(int, args.part.split("/"))
    recipe, predictor = load_models(args.recipe, args.predictor, device)
    fixed = tuple(float(v) for v in args.fixed.split(","))
    dru = r27.load_drunet(r27.DRUNET, expected_sha256=r27.COLOR_CHECKPOINT_SHA256, channels=3,
                          device=device)  # fmt: skip
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    args.out.mkdir(parents=True, exist_ok=True)
    for k in range(part, len(shards), parts):
        path = args.out / f"{args.split}_{k:03d}.pt"
        if valid(path):
            continue
        tick = time.perf_counter()
        rows = [make_sample_chain(c, d, dru, starts, st, mats, device, recipe, predictor, fixed)
                for c, d in shards[k][: args.limit]]  # fmt: skip
        write(rows, path)
        per = (time.perf_counter() - tick) / len(rows)
        print("SHARD", path.name, len(rows), f"{per:.1f}s/sample", flush=True)
    print("SAMPLES_DONE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("samples")
    s.add_argument("--split", choices=("train", "val", "held"), required=True)
    s.add_argument("--frames", type=int, required=True, help="the first N of the split's ids")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--recipe", default="none")
    s.add_argument("--predictor", default="none")
    s.add_argument("--fixed", default="49,1", help="(σ×255, c) when --predictor none")
    s.add_argument("--part", default="0/1")
    s.add_argument("--limit", type=int, default=r27.SHARD, help="smoke: samples per shard")
    args = parser.parse_args()
    samples(args)


if __name__ == "__main__":
    main()
