#!/usr/bin/env python3
"""Build an offline synchronized filter viewer and export reproducible crop contact sheets."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEMPLATE = Path(__file__).with_suffix(".html").read_text()


def build(out):
    data = json.loads((out / "manifest.json").read_text())
    assert json.loads((out / "status.json").read_text())["complete"]
    data["crop_positions"] = json.loads(Path("reports/s24-t1/r20_crops.json").read_text())["yx"]
    expected = len(data["scenes"]) * (len(data["filters"]) + 3)
    assert len(data["results"]) == expected
    for row in data["results"]:
        with Image.open(out / "images" / f"{row['scene']}_{row['filter']}.png") as im:
            assert im.size == (760, 1000) and im.mode == "RGB"
            im.verify()
    (out / "index.html").write_text(
        TEMPLATE.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    )
    summary = []
    for spec in data["filters"]:
        rows = [r for r in data["results"] if r["filter"] == spec["id"]]
        summary.append(
            spec
            | {
                k: float(np.mean([r[k] for r in rows]))
                for k in (
                    "gradient_relative_to_ours",
                    "ripple_relative_to_ours",
                    "change_mae",
                    "seconds",
                )
            }
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    picks = [
        "ours",
        "f01",
        "f03",
        "f08",
        "f12",
        "f16",
        "f19",
        "f23",
        "f29",
        "f33",
        "f35",
        "f39",
        "b6",
    ]
    labels = {"ours": "Original DPIR", "b6": "GDN reference"} | {
        s["id"]: s["label"] for s in data["filters"]
    }
    for scene in ("027", "063"):
        y, x = data["crop_positions"][scene]["max_grad_b6"]
        sheet = Image.new("RGB", (4 * 288, 4 * 330), (18, 25, 35))
        draw = ImageDraw.Draw(sheet)
        font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
        font = (
            ImageFont.truetype(str(font_path), 13)
            if font_path.exists()
            else ImageFont.load_default()
        )
        for i, method in enumerate(picks):
            im = Image.open(out / "images" / f"{scene}_{method}.png")
            patch = im.crop((x, y, x + 192, y + 192)).resize((288, 288), Image.Resampling.NEAREST)
            left, top = (i % 4) * 288, (i // 4) * 330
            sheet.paste(patch, (left, top + 40))
            draw.text((left + 6, top + 5), labels[method][:38], fill="white", font=font)
        sheet.save(out / f"contact-{scene}.png")
    (out / "viewer-validation.json").write_text(
        json.dumps(
            dict(
                images_verified=expected,
                references_present=True,
                ui="Static viewer built; browser UI automation unavailable",
                contact_sheets=["contact-027.png", "contact-063.png"],
            ),
            indent=2,
        )
    )
    print("Built viewer and validated", expected, "images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("/Users/zoharsorek/thesis/artifacts/real-filter-sweep")
    )
    build(parser.parse_args().out)
