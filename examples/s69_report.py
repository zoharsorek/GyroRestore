"""Fixed-H accuracy/regularization evidence, unchanged gates and offline gallery."""

import json
import shutil
from pathlib import Path
from statistics import mean

import torch
from PIL import Image, ImageDraw
from r_gyroblur_real import encode
from s37_recipe_isolation import save_json
from s67_bundle import sha256
from s68_controls import measures
from s69_fixed_h import CASES, KINDS, PARENT, ROOT, frozen_plan


def main():
    torch.set_num_threads(4)
    plan = frozen_plan()
    records = []
    baselines = {}
    comparisons = {arm: [] for arm in ["rho_floor", "sigma_floor", "both"]}
    precision = []
    for case in CASES:
        folder = ROOT / str(case)
        inputs = torch.load(folder / "inputs.pt", weights_only=True)
        assert (
            sha256(folder / "inputs.pt") == plan["sources"][str(PARENT / str(case) / "inputs.pt")]
        )
        stencils_sha = sha256(folder / "fixed-stencils.pt")
        for kind in KINDS:
            source = folder / f"{kind}_s68.pt"
            assert (
                sha256(source)
                == plan["sources"][str(PARENT / str(case) / f"{kind}_eight_continuation.pt")]
            )
            old = torch.load(source, weights_only=True)
            base = measures(old["output"], inputs["X"], inputs["scopes"])
            baselines[f"{case}/{kind}"] = base
            outputs = dict(X=inputs["X"], Y=inputs["observations"][kind], s68=old["output"])
            active = ["tight", "rho_floor", "sigma_floor", "both"]
            if case == 3873 and kind == "matched_noise":
                active += ["repeat_loose"]
            rows = {}
            for arm in active:
                row = json.loads((folder / f"{kind}_{arm}.json").read_text())
                assert row["stencils_sha256"] == stencils_sha
                assert row["inputs_sha256"] == sha256(folder / "inputs.pt")
                assert sha256(folder / row["tensor_file"]) == row["sha256"]
                data = torch.load(folder / row["tensor_file"], weights_only=True)
                assert torch.equal(data["output"], data["stages"][-1]["denoised"])
                assert len(data["stages"]) == 8
                assert measures(data["output"], inputs["X"], inputs["scopes"]) == row["metrics"]
                for s, r in zip(data["stages"], row["stages"], strict=True):
                    assert s["solve"] == r["solve"]
                    assert torch.isfinite(s["solved"]).all() and torch.isfinite(s["denoised"]).all()
                    for label in ["solved", "denoised"]:
                        assert (
                            measures(s[label], inputs["X"], inputs["scopes"])
                            == r[label + "_metrics"]
                        )
                records.append(row)
                rows[arm] = row
                outputs[arm] = data["output"]
                if arm in ["tight", "repeat_loose"]:
                    precision.append(
                        dict(
                            case=case,
                            kind=kind,
                            arm=arm,
                            final_psnr_delta=row["metrics"]["score"]["psnr_unclipped"]
                            - base["score"]["psnr_unclipped"],
                            final_output_delta_rms=float(
                                (data["output"] - old["output"])[:, inputs["scopes"]["score"]]
                                .double()
                                .square()
                                .mean()
                                .sqrt()
                            ),
                            first_solve_delta_rms=float(
                                (data["stages"][0]["solved"] - old["stages"][0]["solved"])[
                                    :, inputs["scopes"]["score"]
                                ]
                                .double()
                                .square()
                                .mean()
                                .sqrt()
                            ),
                        )
                    )
            for arm in comparisons:
                metrics = rows[arm]["metrics"]
                reference = rows["tight"]["metrics"]
                comparisons[arm].append(
                    dict(
                        case=case,
                        kind=kind,
                        psnr_delta=metrics["score"]["psnr_unclipped"]
                        - reference["score"]["psnr_unclipped"],
                        flat_laplacian_ratio=metrics["flat"]["laplacian_error_rms"]
                        / reference["flat"]["laplacian_error_rms"],
                        whole_laplacian_ratio=metrics["score"]["laplacian_error_rms"]
                        / reference["score"]["laplacian_error_rms"],
                        all_converged=rows[arm]["all_converged"],
                    )
                )
            sheet = Image.new("RGB", (192 * 7, 224), "white")
            draw = ImageDraw.Draw(sheet)
            for i, arm in enumerate(["X", "Y", "s68", "tight", "rho_floor", "sigma_floor", "both"]):
                image = outputs[arm]
                sheet.paste(Image.fromarray(encode(image[:, 96:288, 96:288])), (192 * i, 32))
                title = arm
                if arm not in ["X", "Y"]:
                    stats = base if arm == "s68" else rows[arm]["metrics"]
                    title += f" {stats['score']['psnr_unclipped']:.2f}dB"
                draw.text((192 * i + 3, 8), title, fill="black")
            sheet.save(folder / f"{kind}_comparison.png")
            for label in ["X", "Y", "s68"]:
                Image.fromarray(encode(outputs[label][:, 96:288, 96:288])).save(
                    folder / f"{kind}_{label}.png"
                )
            for arm in ["s68", "tight", "rho_floor", "sigma_floor", "both"]:
                error = (outputs[arm] - inputs["X"]).abs()[:, 96:288, 96:288]
                Image.fromarray(
                    (error.clamp(0, 0.1).permute(1, 2, 0).numpy() * 2550).astype("uint8")
                ).save(folder / f"{kind}_{arm}_error.png")
    gates = {}
    for arm, rows in comparisons.items():
        target = [
            r
            for r in rows
            if (r["case"], r["kind"]) in [(3568, "matched_clean"), (3873, "matched_noise")]
        ]
        other = [r for r in rows if r not in target]
        gate = dict(
            all_converged=all(r["all_converged"] for r in rows),
            psnr_guard=all(r["psnr_delta"] >= -0.3 for r in rows),
            target_artifact_reduction=all(r["flat_laplacian_ratio"] <= 0.9 for r in target),
            other_artifact_guard=all(r["flat_laplacian_ratio"] <= 1.05 for r in other),
        )
        gates[arm] = gate | dict(
            numerical_gate=all(gate.values()),
            mean_psnr_delta=mean(r["psnr_delta"] for r in rows),
            comparisons=rows,
        )
    cpu = json.loads((ROOT / "cpu-precision.json").read_text())
    result = dict(
        plan=plan,
        records=records,
        baselines=baselines,
        precision=precision,
        cpu_precision=cpu,
        gates=gates,
        nonconverged=sum(not s["converged"] for r in records for s in r["solves"]),
        total_solves=sum(len(r["solves"]) for r in records),
        note="Numerical gates do not replace visual review; see visual-review.md. "
        "No final or real benchmarking, training or production promotion.",
    )
    save_json(ROOT / "summary.json", result)
    save_json(Path("reports/s69-fixed-h-results.json"), result)
    html = (
        '<meta charset="utf-8"><title>Fixed H: accuracy and regularization</title>'
        "<style>body{font:16px system-ui;background:#182029;color:white;margin:24px}"
        "img{max-width:100%}a{color:#9cf}td,th{padding:8px;text-align:left}</style>"
        "<h1>Fixed H: tighter solves and regularization</h1>"
        "<p>Same matched observations and exact discrete H. All methods8 stages. "
        "s68=rtol1e-5; tight=1e-6. rho_floor strengthens early prior anchoring; "
        "sigma_floor strengthens late denoising; both combines them. "
        "Numerical metrics are unclipped linear RGB; displays use the existing gamma.</p>"
        '<p><a href="README.md">Reuse</a> · <a href="summary.json">Measurements</a> · '
        '<a href="cpu-precision.json">Fixed-matrix CPU reference</a> · '
        '<a href="visual-review.md">Interpretation</a></p>'
    )
    for case in CASES:
        for kind in KINDS:
            html += f'<h2>{case}: {kind}</h2><img src="{case}/{kind}_comparison.png">'
            html += "<table><tr><th>Arm</th><th>PSNR</th><th>Flat Laplacian RMS</th></tr>"
            for arm in ["tight", "rho_floor", "sigma_floor", "both"]:
                record = next(
                    r
                    for r in records
                    if r["case"] == case and r["kind"] == kind and r["arm"] == arm
                )
                m = record["metrics"]
                html += (
                    f"<tr><td>{arm}</td><td>{m['score']['psnr_unclipped']:.3f}</td>"
                    f"<td>{m['flat']['laplacian_error_rms']:.5f}</td></tr>"
                )
            html += "</table>"
            for arm in ["s68", "tight", "rho_floor", "sigma_floor", "both"]:
                html += f"<details><summary>{arm}: errors and intermediate outputs</summary>"
                html += (
                    "<p>RGB absolute error; fixed full scale0.1:</p>"
                    f'<img src="{case}/{kind}_{arm}_error.png">'
                )
                if arm != "s68":
                    for stage in range(1, 9):
                        html += f"<p>Stage{stage}: raw CG / denoised</p>"
                        for label in ["solved", "denoised"]:
                            html += f'<img src="{case}/{kind}_{arm}_{stage:02d}_{label}.png">'
                html += "</details>"
    (ROOT / "index.html").write_text(html)
    (ROOT / "README.md").write_text("""# Fixed-H accuracy and regularization, v1

Two preselected synthetic development cases, clean/noisy matched observations.
No original dataset, real/held-out images or CBSD68, training, RecipeNet/PMA/GDN/
refiner is used. This evaluates inverse controls, not a deployable calibration method.

All methods have8 CG→DRUNet stages. `s68` is the sealed original rtol1e-5 reference.
`tight` only changes CG tolerance to1e-6. At that tighter accuracy, `rho_floor`
sets the minimum data-step prior penalty to0.001, `sigma_floor` sets minimum
linear denoiser sigma to0.015, and `both` applies both. The floors are independent.
Increasing rho anchors the data step more strongly to the previous iterate;
increasing sigma asks the denoiser to remove stronger artifacts, risking detail.
All scores use the same central192/flat masks and unclipped linear RGB as S68.
Gamma2.2/Jacobian sigma conversion,50/255 cap and0.001 gamma floor remain fixed.
Neither operator parameters, input observations, seeds nor pretrained weights change.

`plan.json` was saved before runs, freezing all settings, gates and sources.
The regularization phase starts only if all four tighter paths converge.
A repeat loose run on noisy3873 measures run variation. Gates remain fixed;
failed candidates and nonconverged solves must remain visible in summary.json.
Visual acceptance is separate and recorded in visual-review.md.

## Reuse

`CASE/inputs.pt` contains X, both observations, support/evaluation masks and
poses/masses copied byte-for-byte from S68. `CASE/KIND_ARM.pt` contains full384
final output plus every raw CG and denoised stage, effective sigma, solve stats
and reference-based metrics. `CASE/KIND_s68.pt` is the preserved original control.
All files use CPU tensors/primitives and load with weights_only=True.

`CASE/fixed-stencils.pt` contains the actual MPS float32 interpolation coefficients
and int32 gather indices, plus operator metadata. These freeze the exact discrete
H, including interpolation roundoff. They are not regenerated float64 geometry.
`cpu_from_stencils` promotes coefficients to float64 for arithmetic while retaining
that same matrix. Two first-step reference solves use these coefficients, same
Y/prior/rho and rtol1e-10. Corrected raw references are retained separately. This
is sampled arithmetic verification, not full CPU/MPS eight-stage parity.

The source/ directory snapshots experimental/numerical code. The original DRUNet
checkpoint is referenced by hash, not bundled. Tensor analysis needs no checkpoint
or SSD dataset. Inference replay needs the same environment and checkpoint.
hashes.json protects the completed bundle. Verification is read-only after sealing.

## Reproduce

From repository root with the original S68 artifact and pinned weights:

```bash
.venv/bin/python examples/s69_fixed_h.py --prepare
.venv/bin/python examples/s69_fixed_h.py --all
.venv/bin/python examples/s69_fixed_h.py --cpu
.venv/bin/python examples/s69_report.py
```

Preparation refuses overwrite, completed jobs are checksum-verified and skipped,
and source changes fail the frozen-plan check. Reuse v1 instead of overwriting it.
No per-scene GT best-stage selection or claim of real-image superiority follows.
""")
    shutil.copy2(__file__, ROOT / "source" / Path(__file__).name)
    print(
        json.dumps(
            dict(
                precision=precision,
                cpu=cpu,
                gates=gates,
                total_solves=result["total_solves"],
                nonconverged=result["nonconverged"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
