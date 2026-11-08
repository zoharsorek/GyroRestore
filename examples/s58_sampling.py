"""§58 spatial pixel-footprint / temporal quadrature diagnostic; no training.

Spatial arm integrates the continuous bilinear reconstruction over an observation
pixel with midpoint box quadrature. This changes the pixel-response assumption;
it is not an ideal bandlimited filter and does not undo sensor/preprocessing aliasing.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from r_factorial import AXES, support_of  # noqa: E402
from r_gyroblur_real import FLOOR, K_S22, encode, load  # noqa: E402
from s_solver_check import DRUNET  # noqa: E402

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.geometry import exposure_homographies, pose_count  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402


def footprint(h, w, factor):
    """H maps observation to sharp centers; H @ T shifts observation subpixels.

    Midpoints span [-1/2,1/2]; factor=1 is exactly the original operator.
    MotionBlur supplies the exact transpose of the combined weighted samples.
    """
    if type(factor) is not int or factor < 1:
        raise ValueError("factor must be a positive integer")
    offsets = (torch.arange(factor, dtype=h.dtype, device=h.device) + 0.5) / factor - 0.5
    shifts = []
    for dy in offsets:
        for dx in offsets:
            t = torch.eye(3, dtype=h.dtype, device=h.device)
            t[0, 2], t[1, 2] = dx, dy
            shifts.append(t)
    return (h[:, None] @ torch.stack(shifts)).flatten(0, 1), w.repeat_interleave(
        factor**2
    ) / factor**2


def geometry(meta, temporal=1):
    t = torch.tensor(meta["times_ns"], dtype=torch.float64)
    t = (t - t[0]) * 1e-9
    rates = torch.tensor(meta["raw_rates"], dtype=torch.float64)
    k = torch.tensor(K_S22, dtype=torch.float64).clone()
    k[:2] /= 4
    kw = dict(camera_from_imu=torch.tensor(AXES, dtype=torch.float64))
    n = pose_count(t, rates, k, 0.0, float(t[-1]), (1000, 760), **kw)
    h, w = exposure_homographies(
        t, rates, k, 0.0, float(t[-1]), samples=temporal * (n - 1) + 1, **kw
    )
    return h, w, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="mps")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(
        scenes=["027", "063"],
        crop="192px existing max_grad_b6, 64px halo",
        arms={"baseline": [1, 1], "spatial2": [1, 2], "temporal4": [4, 1], "both": [4, 2]},
        stages=[1, 8],
        cg_steps=300,
        rtol=1e-5,
        start_sigma=49 / 255,
        scope="exploratory monitor crops; no GT, no promotion; sealed data untouched",
        caveat="box pixel response changes model; identity is smoothed; not ideal antialiasing",
    )
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2))
    dru = load_drunet(
        DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=args.device
    )
    crops = json.loads(Path("reports/s24-t1/r20_crops.json").read_text())["yx"]
    monitor = json.loads(Path("reports/gbr-splits.json").read_text())["monitor"]
    rows = []
    for scene in plan["scenes"]:
        assert scene in monitor
        meta, full = load(Path("data/GyroBlur-Real-prep"), scene, args.device)
        cy, cx = crops[scene]["max_grad_b6"]
        top, left = max(0, min(cy - 64, 680)), max(0, min(cx - 64, 440))
        y = full[:, top : top + 320, left : left + 320].contiguous()
        sy, sx = cy - top, cx - left

        def center(x, sy=sy, sx=sx):
            return x[:, sy : sy + 192, sx : sx + 192]

        shift = torch.eye(3, dtype=torch.float64)
        shift[0, 2], shift[1, 2] = left, top
        operators = {}
        counts = {}
        for arm, (temporal, spatial) in plan["arms"].items():
            h, w, n = geometry(meta, temporal)
            h = torch.linalg.inv(shift) @ h @ shift
            h, w = footprint(h, w, spatial)
            operators[arm] = MotionBlur(
                h.float().to(args.device), w.float().to(args.device), (320, 320)
            )
            counts[arm] = dict(base_poses=n, temporal_poses=temporal * (n - 1) + 1, samples=len(w))
        support = np.logical_and.reduce([support_of(op, y, "light_y") for op in operators.values()])
        mask = torch.from_numpy(support).to(args.device)[None].expand_as(y)
        for op in operators.values():
            op.mask = mask[0].clone()
        sigma = max(blind_sigma(y.permute(1, 2, 0).cpu().numpy(), support), FLOOR)
        Image.fromarray(encode(center(y))).save(args.out / f"{scene}_input.png")
        base_images = {}
        for stages in plan["stages"]:
            for arm, op in operators.items():
                tick = time.perf_counter()
                raw_solves = []

                def denoise(x, s, raw_solves=raw_solves, center=center):
                    raw_solves.append(center(x).detach().cpu())
                    return gamma_denoise(dru, x, s, sigma_map=False)

                result = restore_pnp(
                    y,
                    op.forward,
                    op.adjoint,
                    denoise,
                    noise_sigma=sigma,
                    mask=mask,
                    stages=stages,
                    cg_steps=300,
                    rtol=1e-5,
                )
                out = center(result.image).cpu()
                name = f"{scene}_{stages}_{arm}"
                Image.fromarray(encode(out)).save(args.out / f"{name}.png")
                Image.fromarray(encode(raw_solves[-1])).save(args.out / f"{name}_solve.png")
                torch.save({"output": out, "solve": raw_solves[-1]}, args.out / f"{name}.pt")
                if arm == "baseline":
                    base_images[stages] = out
                row = dict(
                    scene=scene,
                    stages=stages,
                    arm=arm,
                    crop_yx=[top, left],
                    center_yx=[cy, cx],
                    sigma=sigma,
                    support_pixels=int(mask[0].sum()),
                    **counts[arm],
                    seconds=time.perf_counter() - tick,
                    solves=[
                        dict(
                            converged=s.converged,
                            iterations=s.iterations,
                            residual_norm=s.residual_norm,
                        )
                        for s in result.solves
                    ],
                    mae_vs_baseline=float((out - base_images[stages]).abs().mean()),
                    encoded_mae_vs_baseline=float(
                        np.abs(encode(out).astype(float) - encode(base_images[stages])).mean()
                    ),
                    outside01=float(((out < 0) | (out > 1)).float().mean()),
                )
                rows.append(row)
                (args.out / "rows.json").write_text(json.dumps(rows, indent=2))
                print(json.dumps(row), flush=True)
                op.drop_cache()
            labels = ["input"] + [f"{stages}_{a}" for a in operators]
            sheet = Image.new("RGB", (192 * 5, 220), "white")
            draw = ImageDraw.Draw(sheet)
            for i, label in enumerate(labels):
                sheet.paste(Image.open(args.out / f"{scene}_{label}.png"), (i * 192, 28))
                draw.text((i * 192 + 4, 8), label, fill="black")
            sheet.save(args.out / f"{scene}_{stages}_contact.png")
    html = '<!doctype html><meta charset="utf-8"><title>Sampling diagnostic</title><h1>Operator sampling diagnostic</h1><p>Two real development crops, fixed support and solver. No ground truth. Spatial2 adds box pixel integration; temporal4 uses four times as many intervals. Click strips for full size.</p>'  # noqa: E501
    for scene in plan["scenes"]:
        for stage in plan["stages"]:
            name = f"{scene}_{stage}_contact.png"
            html += f'<h2>Scene {scene}, {stage} stage(s)</h2><a href="{name}"><img width="960" src="{name}"></a>'  # noqa: E501
    html += '<p><a href="rows.json">Solve diagnostics</a> · <a href="plan.json">Plan</a></p>'
    (args.out / "index.html").write_text(html)
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in args.out.iterdir()
        if f.suffix in (".png", ".pt")
    }
    (args.out / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
