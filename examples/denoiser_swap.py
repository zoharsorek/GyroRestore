"""Denoiser swap (docs/denoiser-swap-spec.md): Restormer in place of DRUNet, frozen weights.

Untrained 018 M0 (floor3, 8 iterations, CG 10), the same dev synthesis and metrics as
u018_pilot's dev pass, with the prior replaced in every iteration by:
  drunet   the published colour DRUNet (the comparator);
  r-blind  Restormer's blind Gaussian colour model (sigma in [0, 50]/255), sigma_k ignored;
  r-snap   Restormer's sigma15/25/50 models, iteration k using the one nearest sigma_k in
           log scale. (Denoiser scaling, z = D15(mu x)/mu, was dropped by local test T6: the
           network is not scale-equivariant, 24.7-29.2 dB vs 38-43 unscaled.)
A wrapper module stands in for DRUNet, so src/gyrorestore/*.py (and the 018 init-cache key)
are untouched. Eval only.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from u018_pilot import S0A_ROWS, build_model, evaluate  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore._vendor.restormer.restormer_arch import Restormer  # noqa: E402

VARIANTS = ("drunet", "r-blind", "r-snap")
SNAP = (15, 25, 50)


def load_restormer(path, device):
    """Restormer's Gaussian colour denoising config (Options/GaussianColorDenoising_*.yml)."""
    model = Restormer(
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="BiasFree",
    )
    model.load_state_dict(torch.load(path, map_location="cpu")["params"], strict=True)
    return model.eval().requires_grad_(False).to(device)


def snap(sigma):
    """The released sigma (of 15, 25, 50 /255) nearest sigma in log scale."""
    return min(SNAP, key=lambda s: abs(math.log(s / (255 * sigma))))


class RestormerPrior(nn.Module):
    """Takes DRUNet's 1 x 4 x H x W input (image + sigma map); returns 1 x 3 x H x W."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleDict({str(k): m for k, m in models.items()})

    def forward(self, stacked):
        if len(self.models) == 1:
            return next(iter(self.models.values()))(stacked[:, :3])
        return self.models[str(snap(float(stacked[0, 3, 0, 0])))](stacked[:, :3])


def make_model(variant, args, device):
    model, _ = build_model(args.drunet, "sigma", 8, 10, device)
    if variant != "drunet":
        names = {"blind": "blind"} if variant == "r-blind" else {s: f"sigma{s}" for s in SNAP}
        path = args.restormer / "restormer_gaussian_color_denoising_{}.pth"
        models = {k: load_restormer(str(path).format(n), device) for k, n in names.items()}
        model.prior = RestormerPrior(models)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/GyroBlur-Synth"))
    parser.add_argument("--drunet", required=True)
    parser.add_argument("--restormer", type=Path, required=True, help="weights directory")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--extend", action="store_true", help="spec: 8 + the next 16 of the 150")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", type=int, default=1_500_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)

    dev_ids = sorted(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    s0a = {json.loads(x)["id"] for x in Path(S0A_ROWS).read_text().splitlines()}
    ids = sorted(dev_ids, key=lambda c: (c not in s0a, c))[: args.cases]
    if args.extend:
        subset = json.loads(Path("reports/u018-subset150.json").read_text())["ids"]
        ids += [c for c in subset if c not in ids][:16]
    starts = [
        int(v)
        for v in (args.root / "train/GyroBlur-Synth_train_starting_point.txt").read_text().split()
    ]
    rows = [line.split() for line in (args.root / "gyro_train.txt").read_text().splitlines()]
    stream = (
        np.array([int(r[0]) for r in rows], np.int64),
        np.array([[float(v) for v in r[1:]] for r in rows]),
    )
    mats = rsblur.matrices()

    results = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_path = args.out.with_suffix(".rows.jsonl")  # one line per finished case, flushed
    for variant in args.variants.split(","):
        model = make_model(variant, args, device)
        parts = []
        for case in ids:  # per case, so an interrupted run keeps every finished row
            part = evaluate(model, [case], args, starts, stream, mats, device, variant)
            parts.append(part)
            with rows_path.open("a") as f:
                f.write(
                    json.dumps({"variant": variant, "seconds": part["seconds"]} | part["rows"][0])
                    + "\n"
                )
        rows = [p["rows"][0] for p in parts]
        seconds = sum(p["seconds"] for p in parts)
        results[variant] = {"label": variant, "rows": rows, "n": len(rows), "seconds": seconds,
                            "mean_psnr": float(np.mean([r["psnr"] for r in rows]))}  # fmt: skip
        del model

    summary = {}
    base = results.get("drunet")
    for variant, result in results.items():
        if base is None or variant == "drunet":
            continue
        pairs = list(zip(base["rows"], result["rows"], strict=True))
        gains = {
            k: [b[k] - a[k] for a, b in pairs if a[k] is not None and b[k] is not None]
            for k in ("psnr", "ssim", "support", "border", "light")
        }
        summary[variant] = {
            k: {"mean": float(np.mean(v)), "better": int(np.sum(np.array(v) > 0)), "n": len(v)}
            for k, v in gains.items()
        } | {"seconds_per_case": result["seconds"] / result["n"]}
    print("SWAP", json.dumps(summary), flush=True)
    args.out.write_text(json.dumps({"ids": ids, "summary": summary} | results, default=str) + "\n")


if __name__ == "__main__":
    main()
