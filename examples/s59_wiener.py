"""Spatially varying Wiener-style inversion: real crops and matched synthetic controls."""

import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from r_factorial import support_of
from r_gyroblur_real import encode, load
from s36_mps_feasibility import ROOT
from s41_component_ablation import load_samples
from s58_sampling import geometry

from gyrorestore.operator import MotionBlur
from gyrorestore.wiener import wiener_solve


def main():
    torch.set_num_threads(4)
    out = Path("../artifacts/operator-wiener")
    out.mkdir(parents=True, exist_ok=False)
    strengths = [0.0001, 0.001, 0.01, 0.1, 1.0]
    plan = dict(
        scenes=["027", "063"],
        strengths=strengths,
        cg_steps=1000,
        rtol=1e-5,
        prior="zero-mean isotropic Gaussian / ridge, no learned components",
        synthetic="Known training sharp image rendered by the same A, noise0 or0.005 linear; inverse-crime sanity controls, not transfer evidence",  # noqa: E501
        real="same 320px crops as §58, central192 display; fixed geometric/light mask",
    )
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    source = load_samples(ROOT / "benchmarks/s40-multi-corruption")["fit"][0]
    gt = source["sharp"][:, 32:352, 32:352].contiguous().to("mps")
    plan["synthetic_training_case"] = int(source["case"])
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    coords = json.loads(Path("reports/s24-t1/r20_crops.json").read_text())["yx"]
    rows = []
    html = '<meta charset="utf-8"><title>Spatially varying Wiener diagnostic</title><h1>Spatially varying Wiener-style deconvolution</h1><p>Full gyro operator, no pooling, no DRUNet/refiner. Raw linear solutions retained. Each row sweeps lambda; smaller values invert more aggressively. Real images have no ground truth. Synthetic rows are matched-operator sanity controls from a known training sharp image, not real-image benchmarks.</p>'  # noqa: E501
    for scene in plan["scenes"]:
        meta, full = load(Path("data/GyroBlur-Real-prep"), scene, "mps")
        cy, cx = coords[scene]["max_grad_b6"]
        reference_dir = ROOT / "benchmarks/r20-gallery"
        html += f"<h2>Scene {scene}: original full-frame references</h2>"
        for name in ["ours", "b6"]:
            patch = Image.open(reference_dir / f"{scene}_{name}.png").crop(
                (cx, cy, cx + 192, cy + 192)
            )
            filename = f"{scene}_reference_{name}.png"
            patch.save(out / filename)
            html += f'<span>{name}: <img src="{filename}"></span>'
        html += "<p>References were solved full-frame; the Wiener tests use crops with context.</p>"
        top, left = cy - 64, cx - 64
        y = full[:, top : top + 320, left : left + 320].contiguous()
        h, w, n = geometry(meta)
        shift = torch.eye(3, dtype=h.dtype)
        shift[0, 2], shift[1, 2] = left, top
        h = torch.linalg.inv(shift) @ h @ shift
        op = MotionBlur(h.float().to("mps"), w.float().to("mps"), (320, 320))
        realmask = torch.from_numpy(support_of(op, y, "light_y")).to("mps")
        noise = torch.randn(gt.shape, generator=torch.Generator().manual_seed(59)).to("mps") * 0.005
        exact = op.forward(gt)
        observations = {"real": y, "matched_clean": exact, "matched_noise": exact + noise * op.mask}
        for kind, observed in observations.items():
            mask = realmask if kind == "real" else op.mask

            def center(x):
                return x[:, 64:-64, 64:-64]

            prefix = f"{scene}_{kind}"
            Image.fromarray(encode(center(observed))).save(out / f"{prefix}_input.png")
            Image.fromarray(encode(center(gt))).save(out / f"{scene}_known_sharp.png")
            for strength in strengths:
                result = wiener_solve(observed, op, strength, mask=mask, steps=1000, rtol=1e-5)
                x = result.image
                residual = (op.forward(x) - observed)[:, mask]
                row = dict(
                    scene=scene,
                    kind=kind,
                    strength=strength,
                    converged=result.converged,
                    iterations=result.iterations,
                    residual_norm=result.residual_norm,
                    reblur_rms=float(residual.square().mean().sqrt()),
                    outside01=float(((center(x) < 0) | (center(x) > 1)).float().mean()),
                    min=float(center(x).min()),
                    max=float(center(x).max()),
                )
                if kind != "real":
                    row["psnr_unclipped"] = float(
                        -10 * (center(x) - center(gt)).square().mean().log10()
                    )
                    row["input_psnr"] = float(
                        -10 * (center(observed) - center(gt)).square().mean().log10()
                    )
                tag = f"{prefix}_{strength:g}"
                Image.fromarray(encode(center(x))).save(out / f"{tag}.png")
                torch.save(x.detach().cpu(), out / f"{tag}.pt")
                rows.append(row)
                (out / "rows.json").write_text(json.dumps(rows, indent=2))
                print(row, flush=True)
            labels = ["input"] + [f"{v:g}" for v in strengths]
            panel = Image.new("RGB", (192 * len(labels), 220), "white")
            draw = ImageDraw.Draw(panel)
            for i, label in enumerate(labels):
                panel.paste(Image.open(out / f"{prefix}_{label}.png"), (i * 192, 28))
                draw.text((i * 192 + 4, 8), "input" if i == 0 else f"lambda={label}", fill="black")
            panel.save(out / f"{prefix}.png")
            html += f'<h2>{scene} / {kind}</h2><a href="{prefix}.png"><img style="max-width:100%" src="{prefix}.png"></a>'  # noqa: E501
            if kind != "real":
                html += f'<p>Known sharp source: <a href="{scene}_known_sharp.png">view</a></p>'
        op.drop_cache()
    (out / "index.html").write_text(
        html + '<p><a href="rows.json">All measurements</a> · <a href="plan.json">Plan</a></p>'
    )
    Path("reports/s59-wiener.json").write_text(json.dumps(dict(plan=plan, rows=rows), indent=2))


if __name__ == "__main__":
    main()
