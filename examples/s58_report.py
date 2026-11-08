"""Package the completed §58 sampling diagnostic without selecting a winning arm."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    out = Path("../artifacts/operator-sampling")
    rows = json.loads((out / "rows.json").read_text())
    assert len(rows) == 16
    source = Path("/Volumes/PortableSSD/Zohar Research/benchmarks/r20-gallery")
    html = """<!doctype html><meta charset="utf-8"><title>Operator sampling</title>
<style>body{font:16px system-ui;background:#14171b;color:#eee;margin:28px}
a{color:#9ed4ff}img{max-width:100%;height:auto}p{max-width:1000px}</style>
<h1>Does operator anti-aliasing fix the duplicates?</h1>
<p>Two real development crops; no ground truth. Spatial2 averages 2×2 subpixel samples;
temporal4 uses four times as many exposure intervals. Both uses both changes.
The same mask, noise estimate, CG tolerance and denoiser schedule are used within each comparison.
Spatial averaging assumes a box pixel response and smooths even an identity warp;
it is not an ideal bandlimited filter.</p>
<p>Eight stages reproduce the old gallery's DPIR schedule on a 320×320 crop, showing its central
192×192 region. One stage uses the first DPIR stage, not the trained all-components chain.
Original gallery outputs were computed full-frame; crop boundary effects can differ.</p>"""
    provenance = {}
    baseline_parity = []
    for scene in ["027", "063"]:
        row = next(r for r in rows if r["scene"] == scene)
        cy, cx = row["center_yx"]
        for suffix in ["png", "json"]:
            path = Path("data/GyroBlur-Real-prep") / f"{scene}.{suffix}"
            provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name in ["ours", "b6"]:
            path = source / f"{scene}_{name}.png"
            provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            Image.open(path).crop((cx, cy, cx + 192, cy + 192)).save(
                out / f"{scene}_gallery_{name}.png"
            )
        original = np.asarray(Image.open(out / f"{scene}_gallery_ours.png"), dtype=float)
        baseline = np.asarray(Image.open(out / f"{scene}_8_baseline.png"), dtype=float)
        baseline_parity.append(
            dict(scene=scene, full_vs_crop_encoded_mae=float(np.abs(original - baseline).mean()))
        )
        for stage in [1, 8]:
            labels = [
                "input",
                "gallery_ours",
                f"{stage}_baseline",
                f"{stage}_spatial2",
                f"{stage}_temporal4",
                f"{stage}_both",
                "gallery_b6",
            ]
            sheet = Image.new("RGB", (192 * len(labels), 220), "white")
            draw = ImageDraw.Draw(sheet)
            for i, label in enumerate(labels):
                sheet.paste(Image.open(out / f"{scene}_{label}.png"), (192 * i, 28))
                draw.text((192 * i + 4, 8), label, fill="black")
            name = f"{scene}_{stage}_comparison.png"
            sheet.save(out / name)
            html += (
                f'<h2>Scene {scene}: {stage} stage(s)</h2><a href="{name}"><img src="{name}"></a>'
            )
            html += "<p>Final pre-denoiser solve: "
            html += (
                " · ".join(
                    f'<a href="{scene}_{stage}_{a}_solve.png">{a}</a>'
                    for a in ["baseline", "spatial2", "temporal4", "both"]
                )
                + "</p>"
            )
    html += (
        '<p><a href="rows.json">All solve records</a> · <a href="plan.json">Plan</a> · '
        '<a href="quadrature.json">Forward quadrature check</a></p>'
    )
    (out / "index.html").write_text(html)
    for name in ["s58_sampling.py", "s58_report.py"]:
        shutil.copy2(Path("examples") / name, out / name)
    solves = [s for r in rows for s in r["solves"]]
    report = dict(
        scope="Two monitor crops only; no real GT, no training, no sealed benchmark",
        rows=rows,
        baseline_parity=baseline_parity,
        converged=sum(s["converged"] for s in solves),
        total_solves=len(solves),
        source_hashes=provenance,
        quadrature=json.loads((out / "quadrature.json").read_text()),
        verification=(
            "5 new numerical tests + 23 legacy operator tests + 4 repository tests passed; "
            "build and focused lint pass. Operator subset coverage 78%; "
            "not a full-suite coverage claim."
        ),
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    Path("reports/s58-sampling-results.json").write_text(json.dumps(report, indent=2))
    files = list(out.glob("*.png"))
    for f in files:
        with Image.open(f) as im:
            im.load()
            assert im.mode == "RGB"
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir()
        if p.is_file() and p.name != "hashes.json"
    }
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))
    print(
        json.dumps(
            dict(
                converged=report["converged"],
                total=report["total_solves"],
                images_verified=len(files),
                baseline_parity=baseline_parity,
            )
        )
    )


if __name__ == "__main__":
    main()
