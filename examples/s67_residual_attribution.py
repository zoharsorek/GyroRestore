"""Reusable forward residual evidence; diagnostics only, no fitting or inversion."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from r_gyroblur_real import encode
from s36_mps_feasibility import ROOT
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s56_dual_pma import loss_mask
from s64_direct_operator import CASES
from s67_bundle import SCHEMA, increments, moments, quantization_screen, sha256

from gyrorestore import hprime, rsblur
from gyrorestore.gyrodeblur import VENDOR
from gyrorestore.operator import MotionBlur

OUT = Path("../artifacts/forward-attribution-v1")
# Coarse exploratory review rectangles, fixed before this audit's measurements.
# They were chosen after earlier image/error inspection; they are NOT blind GT.
BOXES = {
    3873: [[0, 100, 384, 358]],
    3699: [[130, 160, 220, 374]],
    3568: [[72, 125, 384, 377]],
    3514: [[130, 330, 275, 384]],
    3917: [[325, 35, 384, 132]],
}
VARIANTS = {
    "R1_81": (81, 0),
    "R1_161": (161, 0),
    "R1_81_minus0.5ms": (81, -0.0005),
    "R1_81_plus0.5ms": (81, 0.0005),
}


def crop(image, top, left):
    return image[top : top + 384, left : left + 384].permute(2, 0, 1).contiguous()


def dilate(mask, radius=16):
    return F.max_pool2d(mask.float()[None, None], 2 * radius + 1, 1, radius)[0, 0].bool()


def panel(path, sharp, stored, hx, masks):
    overlay = encode(sharp).copy()
    colors = [("foreground_review", [255, 60, 60]), ("uncertain_band", [255, 200, 0])]
    for name, color in colors:
        m = masks[name].numpy()
        overlay[m] = (0.55 * overlay[m] + 0.45 * np.array(color)).astype(np.uint8)
    panels = [
        ("X / review regions (red, amber)", overlay),
        ("Original stored blur", encode(stored)),
        ("Camera H X, R1 / 81", encode(hx)),
        (
            "Absolute error; full scale 0.05",
            ((hx - stored).abs().clamp(0, 0.05).permute(1, 2, 0).numpy() * 5100).astype(np.uint8),
        ),
    ]
    image = Image.new("RGB", (4 * 384, 416), "white")
    draw = ImageDraw.Draw(image)
    for i, (label, array) in enumerate(panels):
        image.paste(Image.fromarray(array), (i * 384, 32))
        draw.text((i * 384 + 4, 8), label, fill="black")
    image.save(path)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "cases").mkdir()
    plan = dict(
        schema=SCHEMA,
        cases=CASES,
        units="linear working RGB [0,1]; CHW, 384x384",
        purpose="forward attribution only; no fitting, inversion, training or benchmark selection",
        variants=VARIANTS,
        review_boxes_xyxy=BOXES,
        uncertainty_radius_px=16,
        annotations="Non-blind exploratory coarse review regions, not segmentation or static GT."
        " Regions chosen after prior sharp/residual inspection. Camera support is included."
        " Background candidates are not certified static. Empty masks are retained.",
        eligibility="intersection of all four operator supports and crop interior16",
        screen="Exploratory truncation interval [Y,Y+1/255]; >=512 pixels, >=99% RGB within"
        " one extra code and violation RMSE<=0.25/255. Not a renderer proof.",
        pipeline_acceptance="full-frame seeded RSBlur plus fp16 must equal cached Y bitwise",
        component_acceptance="ordered float64 increments telescope to Y_cached-HX within 1e-12",
        mc_samples=8,
        mc_seed_rule="670000 + case*10 + replicate; crop simulation for moments only",
        caveats="Original renderer unavailable. No final held-out data. All eight cases reused dev."
        " Ordered stage errors can cancel; their squared errors are not additive.",
        generator_sha256=sha256(__file__),
    )
    save_json(OUT / "plan.json", plan)
    save_json(Path("reports/s67-forward-attribution-plan.json"), plan)
    source_manifest = ROOT / "benchmarks/s45-broader-pilot-canonical/manifest.json"
    metadata = json.loads(source_manifest.read_text())
    manifest = dict(schema=SCHEMA, cases={})
    report = dict(plan=plan, cases={})
    sources = {str(source_manifest): sha256(source_manifest)}
    mats = rsblur.matrices()
    for case in CASES:
        src = ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt"
        item = verified(src)[0]
        rows = [r for r in metadata if r["case"] == case and r["draw_index"] == 0]
        assert len(rows) == 1 and rows[0]["perturbation"]["obj"] == {}
        paths = {
            name: ROOT / f"repo-data/GyroBlur-Synth/train/{name}/{case:06d}.png"
            for name in ["sharp", "avg_blur", "sat_mask"]
        }
        full = {
            name: torch.from_numpy(np.array(Image.open(path).convert("RGB"), dtype=np.float32))
            / 255
            for name, path in paths.items()
        }
        top, left = map(int, item["box"])
        x, b, sat = [crop(full[name], top, left) for name in paths]
        assert torch.equal(x, item["sharp"])
        g = item["geometry"]
        clean = replace(
            g,
            t_d=torch.zeros_like(g.t_d),
            bias=torch.zeros_like(g.bias),
            ois=torch.ones_like(g.ois),
            pivot=torch.zeros_like(g.pivot),
            focal=torch.ones_like(g.focal),
            dr=torch.zeros_like(g.dr),
            white=torch.zeros_like(g.white),
            noise=torch.zeros_like(g.noise),
            count=81,
        )
        predictions, operators, supports = {}, {}, []
        roi = torch.zeros((384, 384), dtype=torch.bool)
        for x0, y0, x1, y1 in BOXES.get(case, []):
            roi[y0:y1, x0:x1] = True
        footprint = roi.clone()
        for name, (count, offset) in VARIANTS.items():
            h, w = hprime.poses(replace(clean, count=count, t_d=clean.t_d + offset))
            op = MotionBlur(h.float(), w.float(), (384, 384), cache_entries=0)
            predictions[name] = op.forward(x)
            operators[name] = dict(
                poses=op.homographies,
                masses=op.weights,
                generated_poses_float64=h,
                generated_masses_float64=w,
                support=op.mask,
                shape=(384, 384),
            )
            supports.append(op.mask)
            if name == "R1_81":
                footprint |= op.forward(roi.float()[None])[0] > 1e-8
        common = torch.stack(supports).all(0)
        inner = torch.zeros_like(common)
        inner[16:-16, 16:-16] = True
        eligible = common & inner
        core = eligible & footprint
        band = eligible & dilate(footprint) & ~footprint
        background = eligible & ~dilate(footprint)
        assert torch.equal(core | band | background, eligible)
        central = torch.zeros_like(common)
        central[96:288, 96:288] = True
        masks = dict(
            common_geometric_support=common,
            eligible=eligible,
            foreground_source_box=roi,
            foreground_camera_footprint=footprint,
            foreground_review=core,
            uncertain_band=band,
            background_candidate=background,
            central192=eligible & central,
            existing_screened_fit192=common & central & loss_mask(item) & ~item["light"][0].bool(),
            original_sat_nonzero=sat.any(0),
            source_clipped_bright=(x >= 254 / 255).any(0),
            source_clipped_dark=(x <= 1 / 255).any(0),
        )
        draw = rsblur.sample(np.random.default_rng(case))
        # Replay full frames: cropping first changes the random draw sequence.
        colour = rsblur.synthesize(
            full["avg_blur"], torch.zeros_like(full["sat_mask"]), draw, mats, noise=False
        )
        deterministic = rsblur.synthesize(
            full["avg_blur"], full["sat_mask"], draw, mats, noise=False
        )
        noisy = rsblur.synthesize(
            full["avg_blur"],
            full["sat_mask"],
            draw,
            mats,
            torch.Generator().manual_seed(case),
            noise=True,
        )
        stages = dict(
            original_avg_blur=b,
            object_augmented=b.clone(),
            colour_without_sat=crop(colour, top, left),
            deterministic_with_sat=crop(deterministic, top, left),
            noisy_seeded=crop(noisy, top, left),
            fp16_replay=crop(noisy.half().float(), top, left),
            actual_cached_y=item["y"],
        )
        exact = torch.equal(stages["fp16_replay"], item["y"])
        assert exact, f"cache replay failed: {case}"
        hx = predictions["R1_81"]
        components = increments(hx, stages)
        closure = float((sum(components.values()) - (item["y"].double() - hx.double())).abs().max())
        assert closure <= 1e-12
        masks["augmentation_sat_influence"] = (
            (stages["deterministic_with_sat"] - stages["colour_without_sat"]).abs().any(0)
        )
        mc_seeds = [670000 + case * 10 + j for j in range(plan["mc_samples"])]
        mc = torch.stack(
            [
                rsblur.synthesize(
                    b.permute(1, 2, 0),
                    sat.permute(1, 2, 0),
                    draw,
                    mats,
                    torch.Generator().manual_seed(seed),
                ).permute(2, 0, 1)
                - stages["deterministic_with_sat"]
                for seed in mc_seeds
            ]
        )
        noise_moments = dict(
            mean=mc.mean(0),
            variance=mc.var(0, unbiased=True),
            second_moment=mc.square().mean(0),
            samples=len(mc),
            seeds=mc_seeds,
        )
        scopes = [
            "eligible",
            "foreground_review",
            "uncertain_band",
            "background_candidate",
            "central192",
            "existing_screened_fit192",
        ]
        metrics = {
            name: {
                scope: moments(pred - b, masks[scope])
                | dict(quantization=quantization_screen(pred, b, masks[scope]))
                for scope in scopes
            }
            for name, pred in predictions.items()
        }
        component_metrics = {
            name: {scope: moments(c, masks[scope]) for scope in scopes}
            for name, c in components.items()
        }
        total_energy = float((hx - b)[:, eligible].double().square().sum())
        concentration = {
            name: dict(
                fraction_of_eligible_pixels=float((m & eligible).sum() / eligible.sum()),
                fraction_of_camera_error_energy=float(
                    (hx - b)[:, m & eligible].double().square().sum()
                )
                / total_energy,
            )
            for name, m in masks.items()
            if name
            in [
                "foreground_review",
                "uncertain_band",
                "background_candidate",
                "augmentation_sat_influence",
                "source_clipped_bright",
            ]
        }
        case_sources = {str(p): sha256(p) for p in [src, *paths.values()]}
        sources.update(case_sources)
        evidence = dict(
            schema=SCHEMA,
            case=case,
            units=plan["units"],
            crop_yx=(top, left),
            X=x,
            Y_original=b,
            Y_cached=item["y"],
            source_sat=sat,
            geometry=asdict(clean),
            operators=operators,
            predictions=predictions,
            stages=stages,
            components=components,
            masks=masks,
            noise_moments=noise_moments,
            rsblur_draw=asdict(draw),
            source_metadata=rows[0],
            source_sha256=case_sources,
            review_boxes_xyxy=BOXES.get(case, []),
        )
        path = OUT / "cases" / f"{case}.pt"
        torch.save(evidence, path)
        manifest["cases"][str(case)] = dict(path=str(path.relative_to(OUT)), sha256=sha256(path))
        report["cases"][str(case)] = dict(
            metrics=metrics,
            component_metrics=component_metrics,
            concentration=concentration,
            exact_cache_replay=exact,
            component_closure_max_abs=closure,
            mc_expected_noise_rms=float(mc[:, :, eligible].square().mean().sqrt()),
            realized_noise_rms=component_metrics["noisy_seeded"]["eligible"]["rmse"],
            sources=case_sources,
        )
        panel(OUT / f"{case}.png", x, b, hx, masks)
        save_json(OUT / "manifest.json", manifest)
        save_json(OUT / "summary.json", report)
        print(
            "SAVED",
            case,
            "background RMSE",
            metrics["R1_81"]["background_candidate"]["rmse"],
            "replay",
            exact,
            flush=True,
        )
    files = [
        Path(__file__),
        Path("examples/s67_bundle.py"),
        Path("tests/test_s67.py"),
        Path("src/gyrorestore/hprime.py"),
        Path("src/gyrorestore/operator.py"),
        Path("src/gyrorestore/rsblur.py"),
        VENDOR / "ORIGIN.json",
        *[VENDOR / "RSBlur" / name for name, _ in rsblur.MATRICES],
    ]
    (OUT / "source").mkdir()
    for path in files:
        shutil.copy2(path, OUT / "source" / path.name)
        sources[str(path.resolve())] = sha256(path)
    shutil.copy2("examples/s67_bundle.py", OUT / "bundle.py")
    save_json(OUT / "source-sha256.json", sources)
    save_json(Path("reports/s67-forward-attribution.json"), report)
    html = '<meta charset="utf-8"><title>Forward residual attribution</title>'
    html += (
        "<style>body{font:16px system-ui;margin:24px;background:#182029;color:white}"
        "img{width:100%}a{color:#9cf}</style>"
    )
    html += "<h1>Forward residual attribution — development evidence</h1>"
    html += "<p>All pixels use linear working RGB for metrics; gallery uses display gamma. "
    html += "Red/amber are coarse non-blind review regions, not motion ground truth. "
    html += "Outside them is background candidate only. Error scale is fixed at 0.05. "
    html += "No model fitting, inversion, training or final benchmark was performed.</p>"
    html += (
        '<p><a href="summary.json">Metrics</a> · '
        '<a href="manifest.json">Tensor manifest</a> · '
        '<a href="README.md">Reuse instructions</a></p>'
    )
    for case in CASES:
        html += f'<h2>{case}</h2><a href="{case}.png"><img src="{case}.png"></a>'
    (OUT / "index.html").write_text(html)


if __name__ == "__main__":
    main()
