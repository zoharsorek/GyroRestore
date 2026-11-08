"""Strong ringing: exact-render/noise controls with the same reference operator."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from r_gyroblur_real import encode
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s56_dual_pma import check_stats, loss_mask
from s62_operator_spectrum import fresh
from s64_restore import FixedExposure, FixedRecipe

from gyrorestore import hprime
from gyrorestore.spatial_blur import SpatialMotionBlur
from gyrorestore.wiener import wiener_solve

CASES = [2515, 3568]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, required=True, choices=CASES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path("../artifacts/strong-blur-exact-control")
    root.mkdir(parents=True, exist_ok=True)
    out = root / str(args.case)
    out.mkdir(exist_ok=False)
    plan = dict(
        cases=CASES,
        selection="visible persistent ringing in §64 car/truck examples, selected before new controls",  # noqa: E501
        observations=["dataset", "matched_clean", "matched_noise"],
        noise_sigma=0.005,
        strengths=[0.0001, 0.001, 0.1],
        wiener_steps=1500,
        rtol=1e-5,
        chain="original frozen one-stage; corrected-reference recipe and nominal exposure; predictor outputs fixed at uncorrected dataset values",  # noqa: E501
        controls="same geometry, masks, chain noise features and frozen weights across observations; exact operator for matched generation and inversion; no clipping of synthetic observations",  # noqa: E501
        limits="paired synthetic diagnostic, no real-image or benchmark gain; clean input does not retune the frozen learned chain",  # noqa: E501
        source_sha256=digest(__file__),
    )  # noqa: E501
    save_json(out / "plan.json", plan)
    save_json(Path("reports/s65-strong-plan.json"), plan)
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    item = verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{args.case}.pt")[0]
    model = fresh().eval().requires_grad_(False)
    ls, lc = model.chain.predict_params(
        item["inputs_h"][None].to("mps"),
        item["sigma_n"][None].to("mps"),
        torch.zeros(1, 10, device="mps"),
    )  # noqa: E501
    model.chain.predict_params = lambda *_: (ls, lc)
    model.chain.recipe = FixedRecipe(item["recipe"])
    model.reweighter = FixedExposure(torch.zeros(item["geometry"].count))
    poses, mass = hprime.poses(item["geometry"], item["recipe"])
    alpha = (mass.float() / mass.float().sum())[:, None, None].expand(-1, *item["y"].shape[-2:])
    op = SpatialMotionBlur(
        poses.float().to("mps"),
        mass.float().to("mps"),
        alpha.to("mps"),
        tuple(item["y"].shape[-2:]),
        cache_entries=250_000_000,
        gather_adjoint=False,
    )  # noqa: E501
    sharp = item["sharp"].to("mps")
    exact = op.forward(sharp)
    noise = (
        torch.randn(sharp.shape, generator=torch.Generator().manual_seed(65000 + args.case)).to(
            "mps"
        )
        * plan["noise_sigma"]
    )  # noqa: E501
    observations = dict(
        dataset=item["y"].to("mps"), matched_clean=exact, matched_noise=exact + noise * op.mask
    )  # noqa: E501
    support = op.mask & ~item["light"][0].bool().to("mps")
    scoring = loss_mask(item).to("mps")
    assert op.mask[scoring].all()
    rows = []

    def save(label, x):
        Image.fromarray(encode(x.cpu()[:, 96:288, 96:288])).save(out / f"{label}.png")
        torch.save(x.cpu(), out / f"{label}.pt")

    save("sharp", sharp)
    for kind, observed in observations.items():
        save(f"{kind}_input", observed)
        changed = item | dict(y=observed.cpu())
        result = model(changed)
        check_stats(result["stats"])
        assert torch.equal(result["poses"].cpu(), poses.float())
        torch.testing.assert_close(result["alpha"].cpu(), alpha, atol=1e-7, rtol=0)
        outputs = dict(
            solved=result["solved"][0].to("mps"),
            denoised=result["denoised"][0].to("mps"),
            chain=result["final"][0].to("mps"),
        )  # noqa: E501
        for label, x in outputs.items():
            save(f"{kind}_{label}", x)
            mse = (x[:, scoring] - sharp[:, scoring]).square().mean()
            rows.append(
                dict(
                    case=args.case,
                    kind=kind,
                    method=label,
                    psnr_unclipped=float(-10 * mse.log10()),  # noqa: E501
                    outside01=float(((x[:, scoring] < 0) | (x[:, scoring] > 1)).float().mean()),
                    reblur_rms=float((op.forward(x) - observed)[:, support].square().mean().sqrt()),
                    stats=result["stats"],
                )
            )  # noqa: E501
        for strength in plan["strengths"]:
            solved = wiener_solve(
                observed, op, strength, mask=support, steps=plan["wiener_steps"], rtol=plan["rtol"]
            )  # noqa: E501
            save(f"{kind}_wiener{strength:g}", solved.image)
            mse = (solved.image[:, scoring] - sharp[:, scoring]).square().mean()
            row = dict(
                case=args.case,
                kind=kind,
                method=f"wiener{strength:g}",
                psnr_unclipped=float(-10 * mse.log10()),
                converged=solved.converged,
                iterations=solved.iterations,  # noqa: E501
                reblur_rms=float(
                    (op.forward(solved.image) - observed)[:, support].square().mean().sqrt()
                ),
            )  # noqa: E501
            rows.append(row)
            print(row, flush=True)
        labels = (
            ["sharp", f"{kind}_input"]
            + [f"{kind}_{s}" for s in ["solved", "denoised", "chain"]]
            + [f"{kind}_wiener{v:g}" for v in plan["strengths"]]
        )  # noqa: E501
        panel = Image.new("RGB", (192 * 4, 224 * 2), "white")
        draw = ImageDraw.Draw(panel)
        for i, label in enumerate(labels):
            x, y = 192 * (i % 4), 224 * (i // 4)
            panel.paste(Image.open(out / f"{label}.png"), (x, y + 32))
            draw.text((x + 3, y + 6), label.replace(kind + "_", ""), fill="black")
        panel.save(out / f"panel_{kind}.png")
        save_json(out / "rows.json", rows)
    report = dict(
        plan=plan,
        case=args.case,
        rows=rows,
        source_sha256=digest(
            ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{args.case}.pt"
        ),
    )  # noqa: E501
    save_json(out / "summary.json", report)
    print("DONE", args.case, flush=True)
    html = '<meta charset="utf-8"><title>Strong blur: exact operator controls</title><style>body{font:16px system-ui;background:#171a20;color:#eee;margin:24px}a{color:#9cf}img{max-width:100%}</style><h1>Strong ringing: exact operator controls</h1><p>Paired synthetic diagnostic. Matched images are rendered and inverted with the exact same reference operator. Clean/noisy controls use identical fixed chain settings to isolate observation mismatch. Original dataset observation included. Raw solutions preserved; displayed images clip only for encoding.</p>'  # noqa: E501
    reports = []
    for case in CASES:
        summary = root / str(case) / "summary.json"
        if not summary.exists():
            continue
        reports.append(json.loads(summary.read_text()))
        for kind in plan["observations"]:
            html += f'<h2>{case} / {kind}</h2><a href="{case}/panel_{kind}.png"><img src="{case}/panel_{kind}.png"></a>'  # noqa: E501
    (root / "index.html").write_text(html)
    if len(reports) == len(CASES):
        save_json(Path("reports/s65-strong-blur.json"), dict(plan=plan, cases=reports))
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "hashes.json"
    }  # noqa: E501
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
