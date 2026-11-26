"""Prepare the released GyroBlur-Real-S DNG and 50 ms gyro window."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rawpy
from PIL import Image


def prepare(scene, dest):
    with rawpy.imread(str(scene / "blurry.dng")) as raw:
        rgb = raw.postprocess(
            use_camera_wb=True,
            output_color=rawpy.ColorSpace.raw,
            no_auto_scale=False,
            no_auto_bright=False,
            gamma=(1, 1),
            output_bps=8,
        )
    crop = ((np.rot90(rgb, k=3) / 255) * 255).astype(np.uint8)[:4000, :3040]
    image = cv2.resize(crop, (760, 1000), interpolation=cv2.INTER_LANCZOS4)
    info = (scene / "image_info.txt").read_text().split()
    rows = [r.split() for r in (scene / "gyro.txt").read_text().splitlines() if r.strip()]
    stamps = np.array([int(r[0]) for r in rows], dtype=np.int64)
    stamp = int(info[0])
    exposure = float(info[2]) / 1e9
    # The benchmark chooses the later sample when both are equally close.
    right = int(np.searchsorted(stamps, stamp, side="right"))
    if not 0 < right < len(rows) or not np.isclose(exposure, 0.05, atol=0.0001):
        raise ValueError(f"{scene.name}: unsupported exposure or gyro coverage")
    start = right - int(stamp - stamps[right - 1] < stamps[right] - stamp)
    window = rows[start : start + 11]
    if len(window) != 11:
        raise ValueError(f"{scene.name}: incomplete gyro interval")
    meta = dict(
        scene=scene.name,
        image_info=info,
        times_ns=[int(r[0]) for r in window],
        raw_rates=[[float(v) for v in r[1:4]] for r in window],
    )
    Image.fromarray(image).save(dest / (scene.name + ".png"))
    (dest / (scene.name + ".json")).write_text(json.dumps(meta) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for scene in sorted(args.source.iterdir()):
        if scene.is_dir() and scene.name.isdigit():
            prepare(scene, args.output)
