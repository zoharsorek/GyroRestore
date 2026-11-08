"""Verify and present the fixed-H stage comparison, including every intermediate."""

import json
import re
import shutil
from pathlib import Path
from statistics import mean, median

import torch
from bokeh.layouts import row as plot_row
from bokeh.models import ColumnDataSource
from bokeh.palettes import Colorblind8
from bokeh.plotting import figure, save
from bokeh.resources import INLINE
from PIL import Image, ImageDraw
from r_gyroblur_real import encode
from s37_recipe_isolation import save_json
from s67_bundle import load_case, sha256
from s68_controls import ARMS, NOISE_SIGMA, measures
from s68_fixed_h import BUNDLE, ROOT


def main():
    torch.set_num_threads(4)
    plan = json.loads((ROOT / "plan.json").read_text())
    reports, verified = [], []
    for case in plan["cases"]:
        folder = ROOT / str(case)
        inputs_path = folder / "inputs.pt"
        inputs = torch.load(inputs_path, weights_only=True)
        original = load_case(BUNDLE, case)
        assert torch.equal(inputs["X"], original["X"])
        for field in ["poses", "masses", "support"]:
            assert torch.equal(inputs["operator"][field], original["operators"]["R1_81"][field])
        sharp, clean = inputs["X"], inputs["observations"]["matched_clean"]
        noise = (
            torch.randn(sharp.shape, generator=torch.Generator().manual_seed(68000 + case))
            * NOISE_SIGMA
        )
        expected = clean + noise * inputs["operator"]["support"]
        assert torch.equal(expected, inputs["observations"]["matched_noise"])
        for kind in plan["conditions"]:
            report = json.loads((folder / f"{kind}.json").read_text())
            assert sha256(inputs_path) == report["inputs_sha256"]
            assert set(report["arms"]) == set(ARMS)
            first_stages = {}
            previews = dict(sharp=sharp, input=inputs["observations"][kind])
            for arm, row in report["arms"].items():
                path = folder / row["tensor_file"]
                assert sha256(path) == row["sha256"]
                data = torch.load(path, weights_only=True)
                assert len(data["stages"]) == ARMS[arm]["stages"]
                assert data["settings"] == ARMS[arm]
                if arm != "one_terminal":
                    first_stages[arm] = data["stages"][0]["solved"]
                assert torch.equal(data["output"], data["stages"][-1]["denoised"])
                assert torch.isfinite(data["output"]).all()
                previews[arm] = data["output"]
                stats = measures(data["output"], sharp, inputs["scopes"])
                assert stats == row["metrics"]
                for stage, stage_row in zip(data["stages"], row["stages"], strict=True):
                    assert stage["solve"] == stage_row["solve"]
                    assert 0 < stage["gamma_sigma_mean"] <= 50 / 255 + 1e-7
                    assert 0 <= stage["gamma_sigma_cap_fraction"] <= 1
                    for label in ["solved", "denoised"]:
                        assert torch.isfinite(stage[label]).all()
                        assert (
                            measures(stage[label], sharp, inputs["scopes"])
                            == stage_row[label + "_metrics"]
                        )
                # Fixed output/GT panels. Error maps share a linear RGB 0.1 full scale.
                panel = Image.new("RGB", (192 * 3, 224), "white")
                draw = ImageDraw.Draw(panel)
                arrays = [
                    encode(sharp[:, 96:288, 96:288]),
                    encode(data["output"][:, 96:288, 96:288]),
                    (
                        (data["output"] - sharp)
                        .abs()[:, 96:288, 96:288]
                        .clamp(0, 0.1)
                        .permute(1, 2, 0)
                        .numpy()
                        * 2550
                    ).astype("uint8"),
                ]
                for i, (label, array) in enumerate(
                    zip(["sharp", arm, "|error| / 0.1"], arrays, strict=True)
                ):
                    panel.paste(Image.fromarray(array), (i * 192, 32))
                    draw.text((i * 192 + 4, 8), label, fill="black")
                panel.save(folder / f"{kind}_{arm}_panel.png")
                verified.append(
                    dict(
                        case=case,
                        kind=kind,
                        arm=arm,
                        solves=len(data["stages"]),
                        nonconverged=sum(not s["solve"]["converged"] for s in data["stages"]),
                    )
                )
            reports.append(report)
            report["shared_first_stage_max_difference"] = max(
                float((value - first_stages["one_original_start"]).abs().max())
                for value in first_stages.values()
            )
            sheet = Image.new("RGB", (192 * 6, 224), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (label, image) in enumerate(previews.items()):
                sheet.paste(Image.fromarray(encode(image[:, 96:288, 96:288])), (192 * i, 32))
                title = label
                if label in ARMS:
                    title += f" {report['arms'][label]['metrics']['score']['psnr_unclipped']:.2f}dB"
                draw.text((192 * i + 3, 8), title, fill="black")
            sheet.save(folder / f"{kind}_comparison.png")
    comparisons = {}
    for kind in plan["conditions"]:
        group = [r for r in reports if r["kind"] == kind]
        comparisons[kind] = {}
        for arm in ["four_continuation", "eight_continuation"]:
            deltas, flat_ratios, strong = [], [], {}
            for row in group:
                candidate = row["arms"][arm]["metrics"]
                base = row["arms"]["one_terminal"]["metrics"]
                delta = candidate["score"]["psnr_unclipped"] - base["score"]["psnr_unclipped"]
                deltas.append(delta)
                flat_ratios.append(
                    candidate["flat"]["laplacian_error_rms"] / base["flat"]["laplacian_error_rms"]
                )
                if row["case"] in [2515, 3568]:
                    strong[str(row["case"])] = delta
            converged = all(
                s["solve"]["converged"]
                for r in group
                for a in [arm, "one_terminal"]
                for s in r["arms"][a]["stages"]
            )
            comparisons[kind][arm] = dict(
                mean_psnr_gain=mean(deltas),
                median_psnr_gain=median(deltas),
                positive_cases=sum(d > 0 for d in deltas),
                total=len(deltas),
                median_flat_laplacian_ratio=median(flat_ratios),
                strong_case_psnr_gains=strong,
                all_solves_converged=converged,
                numerical_development_gate=converged
                and median(deltas) >= 0.3
                and all(d >= -0.1 for d in strong.values())
                and median(flat_ratios) <= 1,
            )
            # Descriptive secondary comparison; does not alter the registered gate.
            secondary = [
                r["arms"][arm]["metrics"]["score"]["psnr_unclipped"]
                - r["arms"]["one_original_start"]["metrics"]["score"]["psnr_unclipped"]
                for r in group
            ]
            comparisons[kind][arm]["versus_original_start"] = dict(
                mean_psnr_gain=mean(secondary),
                median_psnr_gain=median(secondary),
                positive_cases=sum(d > 0 for d in secondary),
                total=len(secondary),
                median_flat_laplacian_ratio=median(
                    r["arms"][arm]["metrics"]["flat"]["laplacian_error_rms"]
                    / r["arms"]["one_original_start"]["metrics"]["flat"]["laplacian_error_rms"]
                    for r in group
                ),
            )
    result = dict(
        plan=plan,
        reports=reports,
        comparisons=comparisons,
        verification=verified,
        visual_review="See visual-review.md; numerical gate "
        "is not a ringing-free or real-image acceptance gate.",
    )
    if (ROOT / "cpu-check.json").exists():
        result["secondary_precision_check"] = json.loads((ROOT / "cpu-check.json").read_text())
    save_json(ROOT / "summary.json", result)
    save_json(Path("reports/s68-fixed-h-results.json"), result)
    plots = []
    for kind in plan["conditions"]:
        plot = figure(
            title=f"{kind}: eight-stage continuation path",
            width=650,
            height=430,
            x_axis_label="Stage (within the fixed 8-stage schedule)",
            y_axis_label="Unclipped linear-RGB PSNR (dB)",
            tooltips=[("Case", "@case"), ("Stage", "@stage"), ("PSNR", "@psnr{0.00}")],
        )
        for color, report in zip(
            Colorblind8, [r for r in reports if r["kind"] == kind], strict=True
        ):
            values = [
                s["denoised_metrics"]["score"]["psnr_unclipped"]
                for s in report["arms"]["eight_continuation"]["stages"]
            ]
            source = ColumnDataSource(
                dict(stage=list(range(1, 9)), psnr=values, case=[str(report["case"])] * 8)
            )
            plot.line("stage", "psnr", source=source, color=color, legend_label=str(report["case"]))
            plot.scatter(
                "stage",
                "psnr",
                source=source,
                color=color,
                size=5,
                legend_label=str(report["case"]),
            )
        plot.legend.click_policy = "hide"
        plots.append(plot)
    save(
        plot_row(*plots),
        filename=str(ROOT / "stage-curves.html"),
        resources=INLINE,
        title="Fixed-H eight-stage paths (not independent stage-count runs)",
    )
    html = (
        '<meta charset="utf-8"><title>Fixed-H restoration stages</title>'
        "<style>body{font:16px system-ui;background:#182029;color:white;margin:24px}"
        "img{max-width:100%}a{color:#9cf}td,th{padding:7px;text-align:left}"
        "details{margin:20px 0}</style><h1>Fixed correct H: one / four / eight stages</h1>"
        "<p>Eight reused synthetic development cases. No calibration/PMA/refiner/training. "
        "Matched clean and sigma0.005 Gaussian-noisy observations. Metrics are unclipped "
        "linear RGB; display uses existing gamma. All stages and raw solves are retained.</p>"
        '<p><a href="README.md">Reuse and limitations</a> · '
        '<a href="summary.json">All measurements</a> · '
        '<a href="stage-curves.html">Stage curves</a> · '
        '<a href="visual-review.md">Visual review</a></p>'
    )
    for kind in plan["conditions"]:
        html += f"<h2>{kind}</h2><table><tr><th>Case</th>"
        html += "".join(f"<th>{arm} PSNR</th>" for arm in ARMS) + "</tr>"
        for row in [r for r in reports if r["kind"] == kind]:
            html += f"<tr><td>{row['case']}</td>"
            html += (
                "".join(
                    f"<td>{row['arms'][arm]['metrics']['score']['psnr_unclipped']:.2f}</td>"
                    for arm in ARMS
                )
                + "</tr>"
            )
        html += "</table>"
        for row in [r for r in reports if r["kind"] == kind]:
            case = row["case"]
            html += f'<h3>{case}</h3><img src="{case}/{kind}_comparison.png">'
            for arm in ARMS:
                html += f'<img src="{case}/{kind}_{arm}_panel.png">'
                html += f"<details><summary>{arm}: raw CG and denoised stages</summary>"
                for i in range(1, ARMS[arm]["stages"] + 1):
                    html += f"<p>Stage {i}: raw CG / denoised</p>"
                    for label in ["solved", "denoised"]:
                        html += f'<img src="{case}/{kind}_{arm}_{i:02d}_{label}.png">'
                html += "</details>"
    (ROOT / "index.html").write_text(html)
    readme = """# Fixed-H stage comparison v1

All eight crops are reused synthetic development examples from forward-attribution-v1.
No held-out real set or CBSD68, training, RecipeNet, PMA, learned schedule predictor,
GDN or refiner was used. The only pretrained network is frozen released colour DRUNet.
This is not a measurement of the deployed learned one-stage chain.

`plan.json` was written before restoration, with seeds, masks, schedules, tolerances,
source and checkpoint hashes. `summary.json` has all per-stage measurements and the
predeclared development gates. Compare primary1/4/8 with matched terminal sigma/rho;
`one_original_start` separately exposes the original DPIR single-stage convention.
Increasing stages also changes continuation path; it is not a pure stage-count effect.
Comparisons against original-start1 are descriptive secondary measurements and do
not replace or revise the predeclared development gate. Per-arm runtime includes
instrumentation and metric extraction, so it is not a deployment speed benchmark.

Same H and its full-support mask generate and invert clean/noisy Y. Noise is unclipped
Gaussian sigma0.005, seed68000+case. Both conditions use algorithm sigma0.005; clean
settings deliberately hold regularization fixed, not claim optimal noiseless recovery.
Only one noise realization per case is used, at a lower noise level than the
earlier cached RSBlur examples. No signal-dependent noise, clipping or source
renderer mismatch is included. Noisy data can sometimes score higher under this
fixed nonlinear prior/schedule; do not interpret that as noise improving physics.
CG works in linear RGB. DRUNet uses gamma2.2 and Jacobian-converted normalized noise,
capped at50/255. No /255 is applied twice. Gamma floor0.001 and output nonnegative
projection are the existing wrapper; no additional output clipping before scoring.
Laplacian/flat-region errors are quantitative artifact proxies, not proof of no ringing.
Pixels outside operator support are not observations; they still affect edge context.

## Reuse

`CASE/inputs.pt`: X, both matched observations, exact fixed poses/masses/support,
evaluation masks, seeds and original evidence hash. `CASE/KIND_ARM.pt`: full final
output and list of every raw CG and denoised intermediate, sigma values, metrics,
CG residuals/convergence and time. Load with `torch.load(..., weights_only=True)`.
All are CPU tensor/primitives; no model object is required for analysis.

Reconstruct H from `inputs['operator']` with MotionBlur. To reproduce measured MPS
results use the source snapshot, pinned DRUNet checkpoint, saved masks and cache
settings; CPU/GPU interpolation and accumulation can differ numerically.
`render_cpu_stream_max_difference` records the difference from the earlier CPU
streamed forward audit. Matched target generation and inversion use the same MPS
backend here. CPU-vs-MPS difference is not dataset-renderer mismatch.

The `source/` directory snapshots the numerical implementation and experiment.
`hashes.json` verifies every other artifact file. Logs retain each fresh condition
process; no failed/nonconverged run should be discarded or called a pass.

The separately registered post-primary CPU check is in cpu-check.json. Both
first data steps converge in float64; the noisy3873 correction RMS0.0015215
fails its0.001 numerical screen (clean3568 passes at0.0007659). This is retained
as precision sensitivity, not relabelled a pass. It is not a full CPU/MPS PnP
comparison. The exact executed secondary source matches cpu-check-plan.json in
source/s68_cpu_check.executed.py; the reproduction script's explicit binding of
synchronous loop variables is retained separately. See visual-review.md.

## Reproduce

From repository root with prepared forward-attribution-v1 and weights:

```bash
.venv/bin/python examples/s68_fixed_h.py --prepare
.venv/bin/python examples/s68_fixed_h.py --all
.venv/bin/python examples/s68_cpu_check.py  # secondary precision diagnostic
.venv/bin/python examples/s68_report.py
```

Preparation refuses overwrite. Run one condition with `--case CASE --kind KIND`.
The batch uses a fresh MPS process per condition; completed reports are checksum-
checked and skipped. Source changes fail the frozen-plan check. Reuse this v1,
or create a new version for changed settings. Final numerical/visual findings are
in visual-review.md and the repository progress log; no real superiority follows.
"""
    (ROOT / "README.md").write_text(readme)
    shutil.copy2(__file__, ROOT / "source" / Path(__file__).name)
    for path, digest in plan["source_sha256"].items():
        assert sha256(path) == digest
    # visual-review.md is written after direct inspection, before final verification.
    links = re.findall(r'(?:href|src)="([^"]+)"', html)
    missing = [link for link in links if not (ROOT / link).is_file()]
    assert missing in [[], ["visual-review.md"]], missing
    print(
        json.dumps(
            dict(
                comparisons=comparisons,
                solves=sum(v["solves"] for v in verified),
                nonconverged=sum(v["nonconverged"] for v in verified),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
