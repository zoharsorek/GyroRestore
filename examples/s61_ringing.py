"""Matched ringing-region comparison: varying H, frozen local path, pooled PSF."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from r_gyroblur_real import FLOOR, encode, load
from s56_dual_pma import initialized
from s58_sampling import geometry
from s_fair_eval import light_y

from gyrorestore.drunet import gamma_denoise
from gyrorestore.histogram_psf import KernelBlur, histogram_psf
from gyrorestore.operator import MotionBlur
from gyrorestore.pnp import blind_sigma, restore_pnp
from gyrorestore.wiener import wiener_solve


def frozen_path(h, point):
    p = h.new_tensor([*point, 1.0])
    q = h @ p
    d = q[:, :2] / q[:, 2:] - p[:2]
    out = torch.eye(3, dtype=h.dtype).repeat(len(h), 1, 1)
    out[:, :2, 2] = d
    return out


def main():
    torch.set_num_threads(4)
    root = Path("../artifacts/ringing-operator-comparison")
    root.mkdir(parents=True, exist_ok=False)
    regions = {"002": [150, 120], "053": [120, 240], "089": [180, 104]}
    plan = dict(
        regions_yx=regions,
        display_size=256,
        solve_size=512,
        selection="fixed after viewing old outputs, before new restorations; strongest visible waves/bands/halos",  # noqa: E501
        arms=["spatial", "frozen_local", "histogram_global"],
        stages=[1, 8],
        wiener=[0.0001, 0.001, 0.01, 0.1, 1.0],
        controls="common fixed mask/noise, exposure times/weights, solver tolerances and frozen DRUNet; frozen-local changes only spatial variation",  # noqa: E501
        caveat="matched context crops, not full-frame reruns; verify baseline reproduces visible failure; real GT absent",  # noqa: E501
    )
    (root / "plan.json").write_text(json.dumps(plan, indent=2))
    chain = initialized("baseline").chain.eval()
    rows = []
    geometry_info = {}
    html = '<meta charset="utf-8"><title>Ringing: varying vs invariant blur</title><style>body{font:16px system-ui;background:#171a20;color:#eee;margin:24px}a{color:#9cf}img{max-width:100%}</style><h1>Ringing regions: matched operator comparison</h1><p>Spatial: varying gyro H. Frozen local: same subpixel trajectory at region center, applied everywhere. Histogram: one globally pooled displacement PSF. All three use the same observation mask, noise and solver settings. These are matched 512px context solves, displayed as 256px crops. Original full-frame output is included to check that the failure is reproduced.</p>'  # noqa: E501
    for scene, (cy, cx) in regions.items():
        assert scene in json.loads(Path("reports/gbr-splits.json").read_text())["monitor"]
        folder = root / scene
        folder.mkdir()
        meta, full = load(Path("data/GyroBlur-Real-prep"), scene, "cpu")
        top = max(0, min(cy - 128, 1000 - 512))
        left = max(0, min(cx - 128, 760 - 512))
        sy, sx = cy - top, cx - left
        y = full[:, top : top + 512, left : left + 512].contiguous()
        light = torch.from_numpy(light_y(y.permute(1, 2, 0)))
        h, w, n = geometry(meta)
        center = (cx + 127.5, cy + 127.5)
        hf = frozen_path(h, center)
        shift = torch.eye(3, dtype=h.dtype)
        shift[0, 2], shift[1, 2] = left, top
        hc = torch.linalg.inv(shift) @ h @ shift
        kernel, info = histogram_psf(h, w, (1000, 760))
        np.save(folder / "psf.npy", kernel.numpy())
        ops = {
            "spatial": MotionBlur(
                hc.float().to("mps"), w.float().to("mps"), (512, 512), cache_entries=50_000_000
            ),
            "frozen_local": MotionBlur(
                hf.float().to("mps"), w.float().to("mps"), (512, 512), cache_entries=50_000_000
            ),
            "histogram_global": KernelBlur(kernel.float(), (512, 512)),
        }
        common = torch.stack([op.mask.cpu() for op in ops.values()]).all(0)
        support = common & ~light
        assert common[sy : sy + 256, sx : sx + 256].all()
        sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), support.numpy()), FLOOR)
        geometry_info[scene] = dict(
            crop_yx=[top, left],
            roi_yx=[cy, cx],
            poses=n,
            sigma=sigma,
            support_pixels=int(support.sum()),
            psf=info,
        )

        def save(label, x, folder=folder, sy=sy, sx=sx):
            Image.fromarray(encode(x[:, sy : sy + 256, sx : sx + 256])).save(
                folder / f"{label}.png"
            )

        save("input", y)
        source = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/r20-gallery")
        for label in ["ours", "b6"]:
            Image.open(source / f"{scene}_{label}.png").crop((cx, cy, cx + 256, cy + 256)).save(
                folder / f"old_{label}.png"
            )
        # Full original context makes the fixed region selection reviewable.
        context = Image.open(source / f"{scene}_ours.png").copy()
        draw = ImageDraw.Draw(context)
        draw.rectangle((cx, cy, cx + 256, cy + 256), outline="red", width=4)
        context.save(folder / "context.png")
        for arm, op in ops.items():
            device = "cpu" if arm == "histogram_global" else "mps"
            op.mask = common.to(device)
            observed = y.to(device)
            mask = support.to(device)
            for stages in plan["stages"]:
                raw = []

                def den(x, s, raw=raw, device=device):
                    raw.append(x.detach().cpu())
                    return gamma_denoise(chain.drunet, x.to("mps"), s, sigma_map=False).to(device)

                with torch.no_grad():
                    result = restore_pnp(
                        observed,
                        op.forward,
                        op.adjoint,
                        den,
                        noise_sigma=sigma,
                        mask=mask[None].expand_as(observed),
                        stages=stages,
                    )
                    label = f"{arm}_dpir{stages}"
                    save(label, result.image.cpu())
                    save(label + "_solve", raw[-1])
                    torch.save(
                        dict(output=result.image.cpu(), solve=raw[-1]), folder / f"{label}.pt"
                    )
                    if stages == 1:
                        residual = op.adjoint(op.forward(raw[-1].to(device)) - observed).cpu()
                        refined = chain.refine(
                            raw[-1][None],
                            result.image.cpu()[None],
                            residual[None],
                            light[None, None].float(),
                            common[None, None].float(),
                        )[0]
                        save(f"{arm}_refiner", refined)
                    rows.append(
                        dict(
                            scene=scene,
                            arm=label,
                            solves=[
                                dict(
                                    converged=s.converged,
                                    iterations=s.iterations,
                                    residual_norm=s.residual_norm,
                                )
                                for s in result.solves
                            ],
                        )
                    )
                    print(rows[-1], flush=True)
            for strength in plan["wiener"]:
                result = wiener_solve(observed, op, strength, mask=mask, steps=1000, rtol=1e-5)
                label = f"{arm}_wiener{strength:g}"
                save(label, result.image.cpu())
                torch.save(result.image.cpu(), folder / f"{label}.pt")
                rows.append(
                    dict(
                        scene=scene,
                        arm=label,
                        converged=result.converged,
                        iterations=result.iterations,
                        residual_norm=result.residual_norm,
                    )
                )
                print(rows[-1], flush=True)
            if hasattr(op, "drop_cache"):
                op.drop_cache()
            torch.mps.empty_cache()
            (root / "rows.json").write_text(json.dumps(rows, indent=2))
        html += f'<h2>Scene {scene}</h2><p><a href="{scene}/context.png">Original ringing image with selected region</a></p>'  # noqa: E501
        panels = {
            "one_stage": ["input", "old_ours"] + [f"{a}_dpir1" for a in ops] + ["old_b6"],
            "eight_stages": ["input", "old_ours"] + [f"{a}_dpir8" for a in ops] + ["old_b6"],
            "raw_solve": ["input"] + [f"{a}_dpir1_solve" for a in ops],
            "refiner": ["input"] + [f"{a}_refiner" for a in ops],
        }
        panels.update(
            {f"wiener_{v:g}": ["input"] + [f"{a}_wiener{v:g}" for a in ops] for v in plan["wiener"]}
        )
        for name, labels in panels.items():
            sheet = Image.new("RGB", (256 * len(labels), 290), "white")
            draw = ImageDraw.Draw(sheet)
            for i, label in enumerate(labels):
                sheet.paste(Image.open(folder / f"{label}.png"), (256 * i, 34))
                draw.text((256 * i + 5, 8), label, fill="black")
            sheet.save(folder / f"panel_{name}.png")
            html += f'<h3>{name}</h3><a href="{scene}/panel_{name}.png"><img src="{scene}/panel_{name}.png"></a>'  # noqa: E501
        (root / "index.html").write_text(html)
    report = dict(plan=plan, geometry=geometry_info, rows=rows)
    (root / "summary.json").write_text(json.dumps(report, indent=2))
    Path("reports/s61-ringing-operators.json").write_text(json.dumps(report, indent=2))
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
