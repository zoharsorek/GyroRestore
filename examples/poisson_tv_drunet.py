"""Run a new Poisson-TV/AdamW + frozen DRUNet configuration on saved inputs.

Consumes the existing S70 inputs.pt schema; also works with a registered synthetic
fixture of the same schema. Never overwrites an output directory. This runner
does not select parameters or access another split automatically.
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from PIL import Image
from r_gyroblur_real import encode

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet
from gyrorestore.operator import MotionBlur
from gyrorestore.poisson_tv import restore_poisson_tv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("../weights/drunet_color.pth"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--lambda-tv", type=float, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--kkt", type=float, default=1e-3)
    parser.add_argument("--shot-scale", type=float)
    parser.add_argument("--background", type=float, default=0)
    parser.add_argument("--eps-counts", type=float, default=1e-6)
    parser.add_argument("--eps-tv", type=float, default=1e-3)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    data = torch.load(args.input, weights_only=True, map_location="cpu")
    sources = [
        Path(__file__),
        Path("src/gyrorestore/poisson_tv.py"),
        Path("src/gyrorestore/pnp.py"),
        Path("src/gyrorestore/operator.py"),
        Path("src/gyrorestore/drunet.py"),
        Path("examples/r_gyroblur_real.py"),
    ]
    plan = dict(
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        input_sha256=digest(args.input),
        weights_sha256=digest(args.weights),
        source_sha256={str(p): digest(p) for p in sources},
        torch=str(torch.__version__),
        stages=8,
        weight_decay=0,
        sigma=float(data["sigma"]),
        model="Poisson surrogate + channelwise smoothed TV + quadratic coupling, "
        "then unchanged frozen gamma-wrapped DRUNet. All eight DPIR stages retained. "
        "Automatic shot scale matches global curvature; it is not photon calibration. "
        "No RecipeNet/PMA/refiner training. Cap hits remain explicit.",
    )
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for index, source in enumerate(sources):
        dest = args.out / "source" / f"{index}-{source.name}"
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(source, dest)
    y = data["y"].to(device)
    op = MotionBlur(
        data["poses"].to(device),
        data["masses"].to(device),
        tuple(y.shape[-2:]),
        mask=data["geometric_support"].to(device),
        cache_entries=160_000_000,
    )
    mask = data["data_support"].to(device)[None].expand_as(y)
    dru = (
        load_drunet(
            args.weights, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device
        )
        .eval()
        .requires_grad_(False)
    )
    start = time.perf_counter()
    stages = []

    def denoise(image, sigma):
        value = gamma_denoise(dru, image, sigma, sigma_map=False)
        stages.append(dict(solved=image.cpu(), denoised=value.cpu(), sigma=sigma))
        print("STAGE", len(stages), flush=True)
        return value

    result = restore_poisson_tv(
        y,
        op.forward,
        denoise,
        noise_sigma=float(data["sigma"]),
        lambda_tv=args.lambda_tv,
        mask=mask,
        shot_scale=args.shot_scale,
        background=args.background,
        lr=args.lr,
        max_steps=args.steps,
        kkt_tolerance=args.kkt,
        eps_counts=args.eps_counts,
        eps_tv=args.eps_tv,
    )
    torch.save(dict(image=result.image.cpu(), stages=stages), args.out / "output.pt")
    Image.fromarray(encode(result.image.cpu())).save(args.out / "output.png")
    report = dict(
        shot_scale=result.shot_scale,
        noise_levels=result.noise_levels,
        seconds=time.perf_counter() - start,
        solves=[
            {
                k: getattr(s, k)
                for k in ("iterations", "converged", "projected_kkt", "objective", "history")
            }
            for s in result.solves
        ],
        all_converged=all(s.converged for s in result.solves),
        output_sha256=digest(args.out / "output.pt"),
        note="Finite smoke/output is not evidence of convergence or improved image quality.",
    )
    assert all(digest(p) == sha for p, sha in plan["source_sha256"].items())
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    hashes = {str(p.relative_to(args.out)): digest(p) for p in args.out.rglob("*") if p.is_file()}
    (args.out / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "solves"}, indent=2))


if __name__ == "__main__":
    main()
