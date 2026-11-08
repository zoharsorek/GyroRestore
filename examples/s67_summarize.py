"""Post-audit interpretation and full-frame context; preserves all primary masks/gates."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from r_gyroblur_real import encode
from s36_mps_feasibility import ROOT
from s37_recipe_isolation import save_json
from s67_bundle import load_case, sha256

OUT = Path("../artifacts/forward-attribution-v1")


def main():
    report = json.loads((OUT / "summary.json").read_text())
    table = "| Case | Eligible RMSE | Background-candidate RMSE | Candidate screen |\n"
    table += "|---|---:|---:|---|\n"
    rows = []
    for case, record in report["cases"].items():
        metrics = record["metrics"]["R1_81"]
        background = metrics["background_candidate"]
        row = dict(
            case=int(case),
            eligible_rmse=metrics["eligible"]["rmse"],
            background_rmse=background["rmse"],
            background_screen=background["quantization"]["exploratory_pass"],
            background_pixels=background["pixels"],
        )
        rows.append(row)
        table += (
            f"| {case} | {row['eligible_rmse']:.6f} | {row['background_rmse']:.6f} | "
            f"{'pass' if row['background_screen'] else 'fail'} |\n"
        )
        data = load_case(OUT, case)
        top, left = data["crop_yx"]
        image = Image.new("RGB", (1280, 380), "white")
        draw = ImageDraw.Draw(image)
        for j, name in enumerate(["sharp", "avg_blur"]):
            path = ROOT / f"repo-data/GyroBlur-Synth/train/{name}/{int(case):06d}.png"
            a = (
                torch.from_numpy(
                    np.array(Image.open(path).convert("RGB"), dtype=np.float32)
                ).permute(2, 0, 1)
                / 255
            )
            panel = Image.fromarray(encode(a))
            ImageDraw.Draw(panel).rectangle(
                (left, top, left + 384, top + 384), outline="red", width=4
            )
            image.paste(panel.resize((640, 360)), (j * 640, 20))
            draw.text((j * 640 + 4, 2), f"{case} {name} / red = audited crop", fill="black")
        image.save(OUT / f"{case}-source-context.png")
    findings = dict(
        stage="post-audit interpretation; original masks, thresholds and failures unchanged",
        rows=rows,
        exact_cache_replays=sum(r["exact_cache_replay"] for r in report["cases"].values()),
        background_screens_passed=sum(r["background_screen"] for r in rows),
        total=8,
        observations=[
            "All eight full-frame seeded RSBlur + fp16 replays equal cached Y bitwise. "
            "All eight source metadata records have empty extra object augmentation.",
            "No camera-only exact stored-image equality is established. Two of eight eligible "
            "whole regions and five of eight background-candidate regions pass the loose, "
            "exploratory quantization screen. Central192 passes five of eight.",
            "3873 and3568 put 99.984% and99.878% of camera residual energy in the coarse "
            "foreground regions, which occupy86.738% and72.026% of eligible pixels. "
            "These broad non-blind regions are not precise motion segmentations.",
            "3699 puts98.062% of camera residual energy in foreground plus uncertainty band. "
            "Background still fails; source context shows the initial woman rectangle misses "
            "parts of the cutout. It cannot certify remaining pixels as static.",
            "3974 has a television mostly outside the crop that blurs into it. 3917 has a "
            "gold cutout and a long residual trail beyond the initial review region. These "
            "background-candidate failures demonstrate incomplete annotations. Do not "
            "relabel them as passes or claim all residuals are foreground motion.",
            "161 instead of81 samples does not remove structured errors. Fixed +/-0.5ms "
            "timing sensitivity is small/mixed and does not solve the source foreground problem.",
            "Augmentation saturation can be large: its ordered increment RMS is0.148456 "
            "on3568. Realized noise RMS0.02135-0.04984 agrees with eight-sample Monte Carlo "
            "RMS to within0.6%. fp16 increment RMS is below0.000072 on all eight. "
            "Ordered increment energies are not additive and do not establish causality.",
            "Known augmentation saturation occurs after original avg_blur. Its spatial "
            "overlap cannot explain away the original source camera-model discrepancy.",
        ],
        next_step="Keep camera geometry and observation effects separate. Before supervised "
        "operator training, obtain independent foreground/occlusion annotations or "
        "use exact camera-only renders for learnability and noise-aware supervision. "
        "Retain unfiltered paired residuals as a separate mismatch diagnostic. "
        "Then test inverse stability on exact-render clean/noisy controls; this audit "
        "does not establish a real-image improvement or an anti-ringing fix.",
        limitation="Eight reused synthetic development examples; non-blind coarse review boxes; "
        "original renderer unavailable; finite MC samples; no real PSNR, training, "
        "deconvolution, sealed real set or CBSD68 use.",
    )
    save_json(OUT / "findings.json", findings)
    save_json(Path("reports/s67-forward-attribution-findings.json"), findings)
    readme = (
        """# Reusable forward-attribution evidence, v1

Eight reused synthetic development crops. This is a diagnostic evidence bundle,
not a training checkpoint or a held-out benchmark. All metrics use linear working
RGB [0,1]; pictures alone use the existing display gamma. No fitted brightness,
registration or gamma correction was applied to the numerical comparison.

## Main measurements

"""
        + table
        + "\n"
        + "\n\n".join(findings["observations"])
        + """

## Reuse

Keep this directory together. The tensor loader requires only Python and PyTorch;
it uses weights_only=True and verifies the manifest SHA256 before reading a case.
It does not require the original SSD dataset, custom Geometry class, or weights.
From a Python process whose import path includes this artifact directory:

```python
from pathlib import Path
from bundle import load_case
from source.operator import MotionBlur

root = Path('/Users/zoharsorek/thesis/artifacts/forward-attribution-v1')
case = load_case(root, 3568)
record = case['operators']['R1_81']
H = MotionBlur(record['poses'], record['masses'], record['shape'],
               mask=record['support'], cache_entries=0)
HX = H.forward(case['X'])
residual = HX - case['Y_original']
mask = case['masks']['eligible']
```

The source copy is a snapshot, so it reproduces the measured operator without
depending on future repository changes. `verification.json` verifies all32 saved
operator applications exactly, all8 case hashes, stage closures and mask partitions.
`hashes.json` checks every other bundle file, including documentation and source.
`source-sha256.json` additionally records the original paths/hashes for provenance.

## Case schema

- `X`, `Y_original`, `Y_cached`, `source_sat`: RGB CHW 384x384 float32.
- `operators`: four fixed diagnostic variants, float32 poses/masses actually
  applied, plus generated float64 values, boolean support and shape. Homographies
  map observation pixel centres into reference sharp coordinates; zero extension.
- `geometry`: tensor-only clean geometry dictionary, including gyro times/rates,
  intrinsics and crop origin. Gyro time is seconds; image coordinates are pixels.
- `predictions`: full camera HX for each variant. Values outside support are zero.
- `stages`: original blur, unchanged object stage, colour processing without
  saturation, deterministic processing with saturation, noisy synthesis, fp16
  storage and actual cached Y. Seed=case, full-frame random stream before cropping.
- `components`: float64 successive stage differences starting at HX. Their sum
  is exactly `Y_cached - HX` here. They can cancel; do not add their squared errors.
- `masks`: common operator support, eligible interior16, coarse foreground review,
  uncertainty band16 and background candidate (disjoint partition of eligible),
  raw source rectangles/support, central192, old error-screened training region,
  original saturation, source clipping flags and later augmentation influence.
  Clipping flags and source rectangles are NOT independent motion ground truth.
- `noise_moments`: eight independent crop-noise draws, saved mean/variance/second
  moment and explicit seeds. These estimate noise statistics, not the exact
  full-frame random realization. Clipping can shift the noise mean.
- `source_metadata`, `rsblur_draw`, `source_sha256`, `review_boxes_xyxy` preserve
  calibration, observation augmentation, crops and the coarse annotation recipe.

`summary.json` has per-channel bias/MAE/RMSE/max errors for every variant/scope,
all ordered increments and descriptive residual-energy concentrations. The
quantization screen assumes truncation intervals [Y,Y+1/255], allowing one extra
code on >=99% RGB pixels and violation RMSE<=0.25/255, >=512 pixels. It is an
exploratory tolerance check, not pixel equality or proof of the original renderer.

`plan.json` was saved before measurement. `findings.json` is explicitly a later
interpretation. Review boxes were non-blind, chosen after prior image/residual
inspection. Their initial failures remain unchanged. Full-frame source context
pictures explain why objects outside a crop can contaminate apparent background.

## Reproduce

From the repository with the existing SSD inputs, run the following once. The
generator refuses to overwrite an existing v1 directory; use a new version path
for a changed experiment. Reuse the existing v1 instead of regenerating it.

```bash
.venv/bin/python examples/s67_residual_attribution.py
.venv/bin/python examples/s67_summarize.py
.venv/bin/python examples/s67_verify.py
```

The generator needs the existing development cache; portable tensor reuse does not.
No sealed real data or CBSD68 were accessed. No training/inversion was performed.
"""
    )
    (OUT / "README.md").write_text(readme)
    html = (
        '<meta charset="utf-8"><title>Forward attribution v1</title>'
        "<style>body{font:16px system-ui;background:#182029;color:white;margin:24px}"
        "img{width:100%}a{color:#9cf}td,th{padding:8px;text-align:left}</style>"
        "<h1>Reusable forward-residual evidence</h1>"
        "<p>Development diagnostics; coarse non-blind regions, not static ground truth. "
        "RGB error maps use fixed 0.05 full scale. Numerical metrics use linear RGB.</p>"
        '<p><a href="README.md">Reuse and interpretation</a> · '
        '<a href="summary.json">Metrics</a> · <a href="findings.json">Findings</a></p>'
    )
    html += (
        "<p>Exact cache replay: 8/8. Background-candidate "
        "tolerance screen: 5/8; this is not exact camera fidelity. "
        "See README and findings.json for failed screens and limitations.</p>"
    )
    html += "<table><tr><th>Case</th><th>Eligible RMSE</th><th>Background RMSE</th>"
    html += "<th>Exploratory screen</th></tr>"
    for row in rows:
        html += (
            f"<tr><td>{row['case']}</td><td>{row['eligible_rmse']:.6f}</td>"
            f"<td>{row['background_rmse']:.6f}</td>"
            f"<td>{'pass' if row['background_screen'] else 'fail'}</td></tr>"
        )
    html += "</table>"
    for case in report["plan"]["cases"]:
        html += (
            f'<h2>{case}</h2><a href="{case}.png"><img src="{case}.png"></a>'
            f'<p>Full-frame source context:</p><img src="{case}-source-context.png">'
        )
    (OUT / "index.html").write_text(html)
    source_hashes = json.loads((OUT / "source-sha256.json").read_text())
    for path in [Path(__file__), Path("examples/s67_verify.py")]:
        shutil.copy2(path, OUT / "source" / path.name)
        source_hashes[str(path.resolve())] = sha256(path)
    save_json(OUT / "source-sha256.json", source_hashes)
    print(table)


if __name__ == "__main__":
    main()
