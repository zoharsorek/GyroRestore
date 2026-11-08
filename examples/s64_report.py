"""Verify direct fits, summarize paired errors, and plot operator fidelity."""

import hashlib
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import save_json
from s47_joint_native import verified
from s64_direct_operator import ARMS, CASES, DirectCorrection

from gyrorestore import hprime
from gyrorestore.spectral_operator import render_region


def main():
    torch.set_num_threads(4)
    root = Path("../artifacts/direct-operator-fit")
    report = json.loads((root / "summary.json").read_text())
    assert len(report["rows"]) == 80 and len(report["restoration"]) == 80
    assert all(r["stats"]["forward_converged"] for r in report["restoration"])
    corrections = {}
    oracle_errors = {}
    update_count = 0
    for case in CASES:
        item = verified(ROOT / "benchmarks/s45-broader-pilot-canonical" / f"case-{case}.pt")[0]
        shape = item["y"].shape[-2:]
        # Exact reachability control: label supervision is never an optimizer loss.
        control = DirectCorrection(item["geometry"].count, wide=True)
        with torch.no_grad():
            value = item["recipe"].double()
            control.raw.copy_(control.bounds * torch.atanh(value / control.bounds))
            h, w = hprime.poses(item["geometry"], control())
            truth, mass = hprime.poses(item["geometry"], item["recipe"])
            predicted, _ = render_region(
                item["sharp"], h.float(), control.weights(w, shape), (96, 96, 192, 192)
            )
            exact, _ = render_region(
                item["sharp"],
                truth.float(),
                mass.float()[:, None, None].expand(-1, *shape),
                (96, 96, 192, 192),
            )
            error = float((predicted - exact).square().mean())
            assert error < 1e-12, error
            oracle_errors[case] = error
        corrections[case] = [i for i, v in enumerate(value) if abs(v) > 3]
        for target in ["matched", "observed"]:
            for arm in ARMS:
                label = f"{target}_{arm}"
                path = root / str(case) / f"{label}.pt"
                assert digest(path) == path.with_name(path.name + ".sha256").read_text().split()[0]
                saved = torch.load(path, weights_only=False, map_location="cpu")
                direct = DirectCorrection(
                    item["geometry"].count,
                    wide=arm == "wide_pivot_pixel",
                    exposure=arm == "recipe_exposure_psd",
                )
                direct.load_state_dict(saved["state_dict"])
                torch.testing.assert_close(
                    direct().detach(),
                    torch.tensor(saved["row"]["prediction"], dtype=torch.double),
                    atol=0,
                    rtol=0,
                )
                assert direct()[4] == 0
                history = json.loads((root / str(case) / f"{label}-history.json").read_text())
                assert len(history) == report["plan"]["steps"] + 1
                assert all(torch.isfinite(torch.tensor(r["objective"])) for r in history)
                assert min(r["objective"] for r in history) <= history[0]["objective"]
                update_count += len(history) - 1
    paired = {}
    for target in ["matched", "observed"]:
        paired[target] = {}
        base = {
            r["case"]: r for r in report["rows"] if r["target"] == target and r["arm"] == "initial"
        }
        base_psnr = {r["case"]: r["psnr"] for r in report["restoration"] if r["arm"] == "initial"}
        for arm in ARMS:
            rr = [r for r in report["rows"] if r["target"] == target and r["arm"] == arm]
            restored = [r for r in report["restoration"] if r["arm"] == f"{target}_{arm}"]
            deltas = [r["psnr"] - base_psnr[r["case"]] for r in restored]
            paired[target][arm] = dict(
                operator_error_reduction_percent=100
                * (
                    1
                    - statistics.mean(r["operator_mse"] for r in rr)
                    / statistics.mean(r["operator_mse"] for r in base.values())
                ),
                operator_improved=sum(
                    r["operator_mse"] < base[r["case"]]["operator_mse"] for r in rr
                ),
                median_case_operator_error_reduction_percent=statistics.median(
                    100 * (1 - r["operator_mse"] / base[r["case"]]["operator_mse"]) for r in rr
                ),
                psnr_delta_mean=statistics.mean(deltas),
                psnr_delta_median=statistics.median(deltas),
                psnr_improved=sum(d > 0 for d in deltas),
                n=len(rr),
            )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    labels = ["Pixel", "Pixel + PSD", "Wider pivot + pixel", "Pixel + PSD + exposure"]
    for ax, target in zip(axes, ["matched", "observed"], strict=True):
        base = {
            r["case"]: r["operator_mse"]
            for r in report["rows"]
            if r["target"] == target and r["arm"] == "initial"
        }
        for arm, label in zip(ARMS, labels, strict=True):
            rr = {
                r["case"]: r["operator_mse"]
                for r in report["rows"]
                if r["target"] == target and r["arm"] == arm
            }
            ax.plot(range(8), [max(rr[c] / base[c], 1e-8) for c in CASES], marker="o", label=label)
        ax.axhline(1, color="black", linestyle="--", label="Initial operator")
        ax.set_yscale("log")
        ax.set_xticks(range(8), [str(c) for c in CASES], rotation=45)
        ax.set_title(f"{target.capitalize()} blur targets")
        ax.set_xlabel("Reused development case")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Operator probe error / initial error (lower is better)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Per-image operator fitting: texture-independent accuracy on 24 paired probes")
    fig.tight_layout()
    fig.savefig(root / "operator-errors.png", dpi=160)
    plt.close(fig)
    html = (root / "index.html").read_text().split("<h2>Case ")[0]
    if 'src="operator-errors.png"' not in html:
        html += '<p><a href="operator-errors.png"><img src="operator-errors.png"></a></p>'
    for case in CASES:
        for target in ["matched", "observed"]:
            html += f'<h2>Case {case} — {target}</h2><a href="{case}/panel_{target}.png"><img src="{case}/panel_{target}.png"></a>'  # noqa: E501
    (root / "index.html").write_text(html)
    for name in re.findall(r'(?:href|src)="([^"]+)"', html):
        assert (root / name).is_file(), name
    images = list(root.rglob("*.png"))
    for path in images:
        with Image.open(path) as image:
            image.load()
            assert image.mode in ["RGB", "RGBA"]
    report["paired_summary"] = paired
    report["verification"] = dict(
        updates=update_count,
        converged_restoration_solves=80,
        exact_reference_reachable_wide_pivot_mse=oracle_errors,
        reference_parameter_indices_outside_original_bounds=corrections,
        images_verified=len(images),
        source_sha256=digest(__file__),
    )
    save_json(root / "summary.json", report)
    save_json(Path("reports/s64-direct-operator.json"), report)
    for p in ["examples/s64_restore.py", "examples/s64_report.py", "tests/test_s64.py"]:
        (root / Path(p).name).write_bytes(Path(p).read_bytes())
    hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "hashes.json"
    }
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(json.dumps(dict(paired=paired, verification=report["verification"]), indent=2))


if __name__ == "__main__":
    main()
