#!/usr/bin/env python3
"""019 §77t: GDN-capacity residual compensator on top of the physics chain
(reports/s77t-hybrid-preregistration.md).

cache   precompute the training/val samples once: ExactHCrops draws (75% perturbed H′) → frozen
        §77p chain x_phys, H′x_phys, mask, support, GDN field of H′; fp16 .pt per sample + manifest.

    python examples/s77t_hybrid.py cache --out DIR [--device mps] [--limit N]
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

P_CKPT = Path.home() / "thesis/weights/s77p-prior/pilot/checkpoints/best-step=001400.ckpt"
DRAWS = {"train": (0, 4), "val": (1, 4)}  # split: (seed, draws per id)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physics(dev):
    from gyrorestore.training.configs.s77p import prior
    from gyrorestore.training.lightning_modules.unrolled_module import build_model

    m = build_model(prior.get_config().model, dev)
    state = torch.load(P_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    return m.to(dev).eval()


def sample(model, s, dev):
    """x_phys, H′x_phys and the GDN field for one ExactHCrops sample."""
    from s71_phase0 import gdn_field

    from gyrorestore.operator import MotionBlur

    shape = tuple(s["y"].shape[-2:])
    op = MotionBlur(s["h"].float().to(dev), s["w"].float().to(dev), shape,
                    cache_entries=50_000_000)  # fmt: skip
    mask = s["mask"][None].expand_as(s["y"]).float().to(dev)
    with torch.no_grad():
        x, _ = model(s["y"].to(dev), s["sigma"], op, mask)
        hx = op.forward(x)
    return x.cpu(), hx.cpu(), gdn_field(op, shape)


def do_cache(args):
    from gyrorestore.training.configs.s77p import prior
    from gyrorestore.training.datasets.exact_h import ExactHCrops

    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = physics(dev)
    params = prior.get_config().data
    manifest = {"p_ckpt_sha256": sha256(P_CKPT), "splits": {}}
    for split, (seed, draws) in DRAWS.items():
        cases = list(params[split].params.cases)
        ds = ExactHCrops(params[split].params.pool, cases, seed=seed, perturbed_share=0.75)
        names = []
        for i, case in enumerate(cases[: args.limit]):
            for draw in range(draws):
                name = f"{split}_{case:06d}_{draw}.pt"
                names.append(name)
                if (out / name).exists():
                    continue
                t0 = time.time()
                ds.loads[i] = draw  # draw index = load count (ExactHCrops' seeding)
                s = ds[i]
                x_phys, hx, field = sample(model, s, dev)
                half = lambda t: t.half().contiguous()  # noqa: E731
                rec = dict(y=half(s["y"]), x=half(s["x"]), x_phys=half(x_phys), hx_phys=half(hx),
                           field=half(field), mask=s["mask"], support=s["support"],
                           sigma=s["sigma"], perturbed=s["perturbed"],
                           consistent=s["consistent"], case=case, draw=draw)  # fmt: skip
                torch.save(rec, out / name)
                print("CACHE", name, int(s["perturbed"]), round(time.time() - t0, 1), flush=True)
        manifest["splits"][split] = names
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("CACHE_COMPLETE", {k: len(v) for k, v in manifest["splits"].items()}, flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["cache"])
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    {"cache": do_cache}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
