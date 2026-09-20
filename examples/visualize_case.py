#!/usr/bin/env python3
"""Render one benchmark case: sharp target, blurred input, restored output, decoded CMF.

Diagnostic rendering only. Reads frozen assets and, when given a completed
`spatial_profile` output directory, its saved predictions; it neither scores nor
re-runs anything. Numbers on the panels come from that run's own JSON.

    uv run --frozen python examples/visualize_case.py \
        --manifest /Volumes/PortableSSD/.../protocol008-full640-manifest.json \
        --profile  /Volumes/PortableSSD/.../cap300-run \
        --output   /tmp/case000001

Without --profile the restored panel is omitted and only the inputs and the decoded
motion field are drawn. Run with --selfcheck to exercise the field maths offline.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from gyrorestore.cmf_operator import decode
from gyrorestore.input_audit import LUMA  # single existing home
from gyrorestore.intake import sha256


def load_asset(manifest_path, record, kind):
    """Resolve one manifest asset and refuse it if the frozen checksum moved."""
    item = record[kind]
    source = manifest_path.parent / item["path"]
    if sha256(source) != item["sha256"]:
        raise ValueError(f"{kind} checksum mismatch: {source}")
    return source


def positions(vectors):
    """Point positions per grid point, as (H/2, W/2, 9, 2) in full-image pixels.

    Repeats `cmf_operator.decode`'s reading of the released field: the 16 channels
    are eight consecutive (dx, dy) increments, cumulatively summed into nine
    positions, then re-origined so index 4 — the exposure midpoint — is zero.
    """
    grid = np.asarray(vectors, dtype=np.float64)
    if grid.ndim != 3 or grid.shape[-1] != 16:
        raise ValueError("require an H/2 x W/2 x 16 released field")
    height, width = grid.shape[:2]
    increments = grid.reshape(height * width, 8, 2)
    offsets = np.concatenate((np.zeros((height * width, 1, 2)), increments.cumsum(1)), axis=1)
    offsets -= offsets[:, 4:5]
    return offsets.reshape(height, width, 9, 2)


def travel(vectors):
    """Full excursion between the first and last sampled instant, and its magnitude."""
    points = positions(vectors)
    span = points[..., 8, :] - points[..., 0, :]
    return span, np.hypot(span[..., 0], span[..., 1])


def to_uint8(plane):
    """Clip a float image to display bytes without rescaling its exposure."""
    return (np.clip(plane, 0, 1) * 255).astype(np.uint8)


def motion_panel(vectors, shape, step=64, gain=1.0):
    """Travel-magnitude ramp at image size, overdrawn with true 9-point trajectories.

    The ramp spans the field's own min..max so spatial structure stays visible when
    every point moves a lot; the drawn paths are the actual sampled positions, at
    true pixel scale by default, so curvature reads rather than being implied.
    """
    points = positions(vectors)
    span = points[..., 8, :] - points[..., 0, :]
    magnitude = np.hypot(span[..., 0], span[..., 1])
    low, high = float(magnitude.min()), float(magnitude.max())
    unit = (magnitude - low) / (high - low) if high > low else np.zeros_like(magnitude)
    ramp = np.stack([unit * 0.20, unit * 0.62, unit * 0.78], -1) + 0.06 * (1 - unit[..., None])
    canvas = Image.fromarray(to_uint8(ramp)).resize((shape[1], shape[0]), Image.BILINEAR)
    pen = ImageDraw.Draw(canvas)
    for y in range(step, shape[0] - step + 1, step):
        for x in range(step, shape[1] - step + 1, step):
            path = [(x + dx * gain, y + dy * gain) for dx, dy in points[y // 2, x // 2]]
            pen.line(path, fill=(255, 255, 255), width=1)
            head = path[-1]
            pen.ellipse((head[0] - 2, head[1] - 2, head[0] + 2, head[1] + 2), fill=(255, 255, 255))
    return np.array(canvas), low, high, float(magnitude.mean())


def captioned(image, text, band=30):
    """Stamp a caption band above a panel."""
    panel = Image.new("RGB", (image.shape[1], image.shape[0] + band), (18, 20, 24))
    panel.paste(Image.fromarray(image), (0, band))
    ImageDraw.Draw(panel).text((10, 9), text, fill=(228, 232, 237))
    return np.array(panel)


def selfcheck():
    """Constant rightward increments must give an 8 px excursion, centred on index 4."""
    grid = np.zeros((3, 4, 16))
    grid[..., 0::2] = 1.0  # every dx increment is +1 px, every dy increment 0
    points = positions(grid)
    assert points.shape == (3, 4, 9, 2), points.shape
    assert np.allclose(points[..., 4, :], 0), "index 4 must be the origin"
    assert np.allclose(points[0, 0, :, 0], np.arange(-4, 5)), points[0, 0, :, 0]
    span, magnitude = travel(grid)
    assert np.allclose(span[..., 0], 8) and np.allclose(span[..., 1], 0), span[0, 0]
    assert np.allclose(magnitude, 8), magnitude[0, 0]
    print("selfcheck OK: 9 positions, origin at index 4, 8.0 px excursion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfcheck", action="store_true", help="run field maths checks and exit")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--profile", type=Path, help="completed spatial_profile output directory")
    parser.add_argument("--arm", default="ircnn_shared_spatial")
    parser.add_argument("--case", default=None, help="case id; default is the manifest's first")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.selfcheck:
        selfcheck()
        return
    if not args.manifest or not args.output:
        parser.error("--manifest and --output are required unless --selfcheck is given")

    spec = json.loads(args.manifest.read_text())
    records = spec["samples"]
    record = records[0] if args.case is None else next(r for r in records if r["id"] == args.case)

    sharp = (
        np.array(Image.open(load_asset(args.manifest, record, "sharp")).convert("RGB"), np.float32)
        / 255
        @ LUMA
    )
    blur = (
        np.array(Image.open(load_asset(args.manifest, record, "blur")).convert("RGB"), np.float32)
        / 255
        @ LUMA
    )
    field, residuals = decode(
        np.load(load_asset(args.manifest, record, "field"), allow_pickle=False)
    )

    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(sharp)).save(args.output / "1-target-sharp.png")
    Image.fromarray(to_uint8(blur)).save(args.output / "2-input-blurred.png")
    panels = [
        captioned(to_uint8(sharp), f"TARGET   sharp reference   id {record['id']}"),
        captioned(to_uint8(blur), "INPUT   blurred observation"),
    ]

    restored = None
    if args.profile:
        saved = args.profile / f"{args.arm}.npy"
        if not saved.exists():
            raise SystemExit(f"no saved prediction at {saved}")
        restored = np.load(saved)
        Image.fromarray(to_uint8(restored)).save(args.output / f"3-restored-{args.arm}.png")
        scores = json.loads((args.profile / f"{args.arm}.json").read_text())["masked"]["full"]
        panels.append(
            captioned(
                to_uint8(restored),
                f"OUTPUT   {args.arm}   {scores['psnr_db']:.3f} dB   SSIM {scores['ssim']:.4f}",
            )
        )
        error = np.abs(restored - sharp)
        Image.fromarray(to_uint8(error / max(float(error.max()), 1e-6))).save(
            args.output / "5-residual-vs-target.png"
        )
        panels.append(
            captioned(
                to_uint8(error / max(float(error.max()), 1e-6)),
                "RESIDUAL   |output - target|, normalised",
            )
        )

    arrows, low, high, mean = motion_panel(field.vectors, field.shape)
    Image.fromarray(arrows).save(args.output / "4-cmf-motion.png")
    panels.append(
        captioned(
            arrows,
            f"DECODED CMF   exposure travel {low:.1f}-{high:.1f} px, mean {mean:.1f} px",
        )
    )

    width = max(p.shape[1] for p in panels)
    sheet = np.concatenate(
        [np.pad(p, ((0, 0), (0, width - p.shape[1]), (0, 0)), constant_values=18) for p in panels]
    )
    Image.fromarray(sheet).save(args.output / "0-contact-sheet.png")

    print(
        json.dumps(
            {
                "id": record["id"],
                "image_shape": list(field.shape),
                "field_shape": list(field.vectors.shape),
                "max_cmf_reprojection_px": max(residuals),
                "travel_px_min": low,
                "travel_px_max": high,
                "mean_travel_px": mean,
                "arm": args.arm if restored is not None else None,
                "written": sorted(p.name for p in args.output.glob("*.png")),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
