"""§60 naive global histogram PSF: fixed DRUNet restoration and Wiener sweep."""

import hashlib
import json
import shutil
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
from gyrorestore.pnp import blind_sigma, restore_pnp
from gyrorestore.wiener import wiener_solve


def main():
    torch.set_num_threads(4)
    out = Path("../artifacts/histogram-psf")
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(
        scenes=["027", "063"],
        frame="full1000x760; display same192px crops as §§58/59",
        kernels=["legacy_bins", "unit_bins"],
        grid="50x50 central +/-200px, one kernel per frame",
        geometry="current gyro/intrinsics/reference and trapezoid masses; histogram offsets = minus sampling displacement",  # noqa: E501
        stages=[1, 8],
        wiener=[0.0001, 0.001, 0.01, 0.1, 1.0],
        fixed="same mask/noise/schedule for both kernels, no learned operator correction",
        refiner="original frozen refiner applied after one fixed DPIR stage, not a retrained end-to-end model",  # noqa: E501
        boundaries="zero extension, padded linear FFT convolution, exact transpose",
        limits="two monitor scenes, no real GT or promotion; no held-out use",
    )
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    chain = initialized("baseline").chain.eval()
    crops = json.loads(Path("reports/s24-t1/r20_crops.json").read_text())["yx"]
    rows = []
    html = '<meta charset="utf-8"><title>Naive global PSF</title><style>body{font:16px system-ui;margin:24px;background:#181a20;color:white}a{color:#9cf}img{max-width:100%}</style><h1>One histogram PSF per image</h1><p>Full-frame restoration, shown at the same crops as the previous diagnostics. No spatially varying blur. Legacy and exact one-pixel bins. DPIR uses the frozen gamma-wrapped DRUNet; refiner output is separate. Wiener uses no learned prior. Click panels for full size.</p>'  # noqa: E501
    for scene in plan["scenes"]:
        meta, y = load(Path("data/GyroBlur-Real-prep"), scene, "cpu")
        h, w, n = geometry(meta)
        light = torch.from_numpy(light_y(y.permute(1, 2, 0)))
        ops = {}
        for name in plan["kernels"]:
            kernel, info = histogram_psf(h, w, y.shape[-2:], legacy_bins=name == "legacy_bins")
            ops[name] = KernelBlur(kernel.float(), y.shape[-2:])
            np.save(out / f"{scene}_{name}_psf.npy", kernel.numpy())
            Image.fromarray((kernel.numpy() / kernel.max().item() * 255).astype(np.uint8)).resize(
                (260, 260), Image.Resampling.NEAREST
            ).save(out / f"{scene}_{name}_psf.png")
            (out / f"{scene}_{name}_psf.json").write_text(json.dumps(info, indent=2))
        common = torch.stack([o.mask for o in ops.values()]).all(0)
        support = common & ~light
        sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), support.numpy()), FLOOR)
        cy, cx = crops[scene]["max_grad_b6"]

        def save(name, x, scene=scene, cy=cy, cx=cx):
            pixels = encode(x)
            Image.fromarray(pixels).save(out / f"{scene}_{name}.png")
            Image.fromarray(pixels[cy : cy + 192, cx : cx + 192]).save(
                out / f"{scene}_{name}_crop.png"
            )

        save("input", y)
        refdir = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/r20-gallery")
        for name in ["ours", "b6"]:
            im = Image.open(refdir / f"{scene}_{name}.png")
            im.crop((cx, cy, cx + 192, cy + 192)).save(out / f"{scene}_reference_{name}_crop.png")
        for name, op in ops.items():
            op.mask = common
            html += f'<h2>{scene}: {name}</h2><a href="{scene}_{name}_psf.npy"><img width="180" src="{scene}_{name}_psf.png"></a>'  # noqa: E501
            for stages in plan["stages"]:
                raw = []

                def den(x, s, raw=raw):
                    raw.append(x.detach().clone())
                    return gamma_denoise(chain.drunet, x.to("mps"), s, sigma_map=False).cpu()

                with torch.no_grad():
                    result = restore_pnp(
                        y,
                        op.forward,
                        op.adjoint,
                        den,
                        noise_sigma=sigma,
                        mask=support[None].expand_as(y),
                        stages=stages,
                    )
                    label = f"{name}_dpir{stages}"
                    save(label, result.image)
                    save(label + "_solve", raw[-1])
                    torch.save(
                        dict(output=result.image, solve=raw[-1]), out / f"{scene}_{label}.pt"
                    )
                    if stages == 1:
                        residual = op.adjoint(op.forward(raw[-1]) - y)
                        refined = chain.refine(
                            raw[-1][None],
                            result.image[None],
                            residual[None],
                            light[None, None].float(),
                            common[None, None].float(),
                        )[0]
                        save(name + "_refiner", refined)
                    row = dict(
                        scene=scene,
                        arm=label,
                        sigma=sigma,
                        solves=[
                            dict(
                                converged=s.converged,
                                iterations=s.iterations,
                                residual_norm=s.residual_norm,
                            )
                            for s in result.solves
                        ],
                    )
                    rows.append(row)
                    print(row, flush=True)
            for strength in plan["wiener"]:
                result = wiener_solve(y, op, strength, mask=support, steps=1000, rtol=1e-5)
                label = f"{name}_wiener{strength:g}"
                save(label, result.image)
                torch.save(result.image, out / f"{scene}_{label}.pt")
                rows.append(
                    dict(
                        scene=scene,
                        arm=label,
                        strength=strength,
                        converged=result.converged,
                        iterations=result.iterations,
                        residual_norm=result.residual_norm,
                        outside01=float(((result.image < 0) | (result.image > 1)).float().mean()),
                    )
                )
                print(rows[-1], flush=True)
            panels = {
                "DRUNet": [
                    "input",
                    "reference_ours",
                    name + "_dpir1_solve",
                    name + "_dpir1",
                    name + "_refiner",
                    name + "_dpir8",
                    "reference_b6",
                ],
                "Wiener": ["input"] + [f"{name}_wiener{v:g}" for v in plan["wiener"]],
            }
            for title, labels in panels.items():
                sheet = Image.new("RGB", (192 * len(labels), 230), "white")
                draw = ImageDraw.Draw(sheet)
                for i, label in enumerate(labels):
                    sheet.paste(Image.open(out / f"{scene}_{label}_crop.png"), (192 * i, 38))
                    draw.text((192 * i + 3, 5), label.replace(name + "_", ""), fill="black")
                filename = f"{scene}_{name}_{title}.png"
                sheet.save(out / filename)
                html += f'<h3>{title}</h3><a href="{filename}"><img src="{filename}"></a>'
                html += (
                    "<p>"
                    + " · ".join(
                        f'<a href="{scene}_{label}.png">{label}</a>'
                        for label in labels
                        if not label.startswith("reference")
                    )
                    + "</p>"
                )
            (out / "rows.json").write_text(json.dumps(rows, indent=2))
    (out / "index.html").write_text(
        html + '<p><a href="plan.json">Plan</a> · <a href="rows.json">Solve records</a></p>'
    )
    report = dict(plan=plan, rows=rows)
    Path("reports/s60-histogram.json").write_text(json.dumps(report, indent=2))
    for p in [Path(__file__), Path("src/gyrorestore/histogram_psf.py")]:
        shutil.copy2(p, out / p.name)
    (out / "hashes.json").write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in out.iterdir()
                if p.is_file() and p.name != "hashes.json"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
