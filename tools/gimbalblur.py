"""Score observed images on the fixed 43-scene GimbalBlur transfer panel."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def metrics(v, x):
    # Same float64 Gaussian SSIM (sigma 1.5, 11x11, population covariance) as official plain mode.
    a = v.astype("d") / 255
    b = x.astype("d") / 255

    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    ma, mb = blur(a), blur(b)
    va = blur(a * a) - ma * ma
    vb = blur(b * b) - mb * mb
    cab = blur(a * b) - ma * mb
    s = ((2 * ma * mb + 0.0001) * (2 * cab + 0.0009)) / (
        (ma * ma + mb * mb + 0.0001) * (va + vb + 0.0009)
    )
    return dict(psnr=float(-10 * np.log10(np.mean((a - b) ** 2))), ssim=float(s[5:-5, 5:-5].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "benchmarks/gimbalblur.csv"
    with manifest.open() as f, args.output.open("x") as dest:
        writer = csv.writer(dest)
        writer.writerow(["scene", "psnr", "ssim"])
        for r in csv.DictReader(f):
            if r["method"] != "blurry":
                continue
            with (
                Image.open(args.dataset / r["observed"]) as obs,
                Image.open(args.dataset / r["reference"]) as gt,
            ):
                scores = metrics(np.array(obs.convert("RGB")), np.array(gt.convert("RGB")))
            writer.writerow([r["scene"], scores["psnr"], scores["ssim"]])


if __name__ == "__main__":
    main()
