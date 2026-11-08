"""Paired real monitor measurements and full-frame/fixed-crop comparison gallery."""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from s37_recipe_isolation import save_json
from s67_bundle import sha256
from s70_real import ROOT


def main():
    plan = json.loads((ROOT / "plan.json").read_text())
    rows = []
    differences = []
    for scene in plan["scenes"]:
        folder = ROOT / scene
        scores = json.loads((folder / "scores-corrected.json").read_text())
        restoration = json.loads((folder / "restoration.json").read_text())
        assert sha256(folder / "outputs.pt") == restoration["outputs_sha256"]
        assert sha256(folder / "inputs.pt") == restoration["inputs_sha256"]
        images = {}
        for arm in plan["arms"]:
            path = folder / f"{arm}.png"
            assert sha256(path) == scores["arms"][arm]["sha256"]
            images[arm] = Image.open(path).convert("RGB")
            assert images[arm].size == (760, 1000)
        delta = np.asarray(images["eight_tight"], dtype=float) - np.asarray(
            images["old_eight"], dtype=float
        )
        differences.append(
            dict(
                scene=scene,
                mean_abs_code=float(np.abs(delta).mean()),
                max_abs_code=float(np.abs(delta).max()),
                changed_rgb_pixel_fraction=float((delta != 0).any(-1).mean()),
            )
        )
        rows.append(dict(scene=scene, metrics=scores["arms"], restoration=restoration))
        # All prior crops retained, including random/highlight regions, plus3 known ringing ROIs.
        crops = {
            name: (*yx, plan["crops"]["size"]) for name, yx in plan["crops"]["yx"][scene].items()
        }
        if scene in plan["ringing_regions"]:
            crops["prior_ringing"] = (*plan["ringing_regions"][scene], 256)
        for label, (top, left, size) in crops.items():
            assert 0 <= top <= 1000 - size and 0 <= left <= 760 - size
            panel = Image.new("RGB", (size * 5, size + 32), "white")
            draw = ImageDraw.Draw(panel)
            for i, arm in enumerate(plan["arms"]):
                panel.paste(images[arm].crop((left, top, left + size, top + size)), (i * size, 32))
                draw.text((i * size + 3, 8), arm, fill="black")
            panel.save(folder / f"crop_{label}.png")
        panel = Image.new("RGB", (228 * 5, 332), "white")
        draw = ImageDraw.Draw(panel)
        for i, arm in enumerate(plan["arms"]):
            panel.paste(images[arm].resize((228, 300)), (228 * i, 32))
            draw.text((228 * i + 3, 8), arm, fill="black")
        panel.save(folder / "overview.png")
    means = {
        arm: {
            metric: float(np.mean([r["metrics"][arm][metric] for r in rows]))
            for metric in ["topiq", "niqe"]
        }
        for arm in plan["arms"]
    }
    pairs = {}
    for base in ["gdn_cached", "old_eight", "one_tight"]:
        pairs[base] = {}
        for metric in ["topiq", "niqe"]:
            d = np.array(
                [r["metrics"]["eight_tight"][metric] - r["metrics"][base][metric] for r in rows]
            )
            samples = np.random.default_rng(70).integers(0, len(d), (10000, len(d)))
            interval = np.quantile(d[samples].mean(1), [0.025, 0.975])
            pairs[base][metric] = dict(
                mean_delta=float(d.mean()),
                descriptive_paired_bootstrap95=interval.tolist(),
                eight_better=int((d > 0).sum() if metric == "topiq" else (d < 0).sum()),
                total=len(d),
            )
    result = dict(
        plan=plan,
        metric_correction=json.loads((ROOT / "metric-correction.json").read_text()),
        means=means,
        pairs=pairs,
        rows=rows,
        old_new_image_differences=differences,
        mean_old_new_abs_code=float(np.mean([r["mean_abs_code"] for r in differences])),
        cg_solves=sum(len(r["restoration"]["solves"]) for r in rows),
        nonconverged=sum(not s["converged"] for r in rows for s in r["restoration"]["solves"]),
        note="Development only; no real sharp GT, no PSNR. NR metrics are weak proxies. "
        "Bootstrap intervals do not turn reused monitor scenes into a held-out test. "
        "One-stage output is the exact first denoised stage of the current8-stage run. "
        "Old gallery already used8 stages; compare practical differences, not just ranks.",
    )
    save_json(ROOT / "summary.json", result)
    save_json(Path("reports/s70-real-development-results.json"), result)
    html = (
        '<meta charset="utf-8"><title>Real development: frozen iterative restoration vs GDN</title>'
        "<style>body{font:16px system-ui;background:#182029;color:white;margin:24px}"
        "img{max-width:100%}a{color:#9cf}td,th{padding:8px;text-align:left}</style>"
        "<h1>20 real monitor scenes: full-frame and fixed crops</h1>"
        "<p>Input / cached published GDN / previous8-stage gallery / current1 / current8. "
        "Current8 uses tighter CG and fixed gyro H with frozen gamma-wrapped DRUNet. "
        "No RecipeNet/PMA/refiner or training. The previous real gallery already used8 stages. "
        "No real sharp GT or PSNR. The sealed69 scenes remain untouched.</p>"
        '<p><a href="README.md">Reuse</a> · <a href="summary.json">Measurements</a> · '
        '<a href="visual-review.md">Interpretation and limitations</a></p>'
        "<table><tr><th>Arm</th><th>TopIQ-NR ↑</th><th>NIQE ↓</th></tr>"
    )
    for arm in plan["arms"]:
        html += (
            f"<tr><td>{arm}</td><td>{means[arm]['topiq']:.6f}</td>"
            f"<td>{means[arm]['niqe']:.4f}</td></tr>"
        )
    html += "</table>"
    for row in rows:
        scene = row["scene"]
        html += f'<h2>{scene}</h2><img src="{scene}/overview.png"><p>Original full frames: '
        html += (
            " · ".join(f'<a href="{scene}/{arm}.png">{arm}</a>' for arm in plan["arms"]) + "</p>"
        )
        for label in plan["crops"]["yx"][scene]:
            html += f'<h3>Previously fixed crop: {label}</h3><img src="{scene}/crop_{label}.png">'
        if scene in plan["ringing_regions"]:
            html += (
                "<h3>Previously inspected ringing region</h3>"
                f'<img src="{scene}/crop_prior_ringing.png">'
            )
    (ROOT / "index.html").write_text(html)
    (ROOT / "README.md").write_text("""# Real-development stage comparison, v1

All20 existing GyroBlur-Real monitor scenes, full1000x760 frames. No new scene
selection, calibration, training, sealed69 evaluation or CBSD68 access. There is
no sharp real GT and no real PSNR. This evaluates the frozen analytic gyro-H /
DRUNet iterative reference, not the trained full RecipeNet/PMA/refiner chain.

The original blurry inputs match the old gallery bit-for-bit after the standard
B6 gamma2.2/uint8 truncation encoding. Published-weight GDN and previous8-stage
outputs are reused byte-for-byte. Their generation path is snapshotted in
source/r_gallery.py. Their cached attribution is historical, not a fresh GDN run.

Current1 and current8 use exactly the same H, data mask, noise estimate, weights
and initialization. One-stage is the first denoised output of the8-stage path;
its first rho/sigma matches an independent1-stage original DPIR schedule.
Current8 uses rtol1e-6, CG cap1500, frozen released colour DRUNet with the existing
gamma/Jacobian conversion and sigma cap. Same real noise rule=max(blind,7.65/255).
The data mask excludes input-derived saturation; the H geometric mask remains
unchanged. No failed S69 regularization floor is promoted or tuned on real scores.

The old real gallery ALREADY used8 stages. Any gain over current1 demonstrates
iteration under the current configuration; it is not a newly introduced benefit
over the old real method. Old-versus-current is a historical-output comparison,
not a controlled pure stage-count ablation. See actual encoded-image differences.

TopIQ-NR KonIQ and corrected NIQE-MATLAB use identical settings across all five
encoded outputs. metric-correction.json records the correct cached MATLAB model.
The original adapter incorrectly supplied standard NIQE parameters to the MATLAB
variant. Original scores.json, metric-execution.json, and initial summary are
retained; scores-corrected.json changes only NIQE, not TopIQ or image outputs.
Both are weak no-reference proxies. Paired scene-bootstrap intervals (10000,
seed70) are descriptive and do not correct repeated use of this development set.
Do not use metric gains alone to claim artifact removal or held-out superiority.

## Reuse

SCENE/inputs.pt contains the original linear working RGB observation, fixed gyro
poses/masses, geometric/data masks, sigma and metadata. SCENE/outputs.pt contains
current1/current8 and every full-resolution raw CG / denoised stage with true
solve convergence diagnostics. Load with torch.load(...,weights_only=True).
SCENE/restoration.json, scores.json and scores-corrected.json retain all evidence.
These are tensor/primitives-only packages; analysis requires neither original
SSD inputs nor model checkpoints. Re-running inference needs pinned weights.

The gallery includes ALL20 full frames plus all previously fixed max-gradient,
random and highlight crops, and the three previously inspected ringing ROIs.
Overview images are resized for display only; metrics and linked PNGs use the
full resolution. No crop was selected using the new outputs.

source/ snapshots the numerical/experimental code; local checkpoints are
referenced by hash, not bundled. hashes.json protects the completed bundle.
See visual-review.md and validation.json for actual findings and limitations.

## Reproduce

From repository root with existing prepared real inputs, old gallery and weights:

```bash
.venv/bin/python examples/s70_real.py --prepare
.venv/bin/python examples/s70_real.py --all
.venv/bin/python examples/s70_score.py
.venv/bin/python examples/s70_metric_correction.py
.venv/bin/python examples/s70_report.py
```

Preparation refuses overwrite; each monitor scene gets a fresh MPS process.
Only plan-listed scenes can run; source/split hashes are checked. Scoring may
run concurrently and waits for completed restoration markers. Do not overwrite
v1 to test revised settings; reuse the saved evidence or create a new version.
""")
    for p in [
        Path(__file__),
        Path("examples/s70_score.py"),
        Path("examples/s70_metric_correction.py"),
        Path("examples/s50_real_development.py"),
        Path("src/gyrorestore/geometry.py"),
    ]:
        shutil.copy2(p, ROOT / "source" / p.name)
    save_json(
        ROOT / "supplemental-source-sha256.json",
        {
            str(p): sha256(p)
            for p in [
                Path(__file__),
                Path("examples/s70_score.py"),
                Path("examples/s70_metric_correction.py"),
                Path("examples/s50_real_development.py"),
                Path("src/gyrorestore/geometry.py"),
            ]
        },
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ["means", "pairs", "mean_old_new_abs_code", "cg_solves", "nonconverged"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
