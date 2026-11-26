"""Reproduce measured-gyro GDN and the pre-tree hybrid on the 43-scene panel."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from evaluate import read_rgb
from gimbalblur import metrics
from paper_results import linear_tensor, official_model
from scipy.spatial.transform import Rotation
from scorecard import BENCHMARKS
from torch.nn.functional import pad

from gyrorestore.initializer import predict
from gyrorestore.pipeline import Restorer

records = BENCHMARKS.parent / "reproduction/records"
intr = json.loads((records / "gimbal-intrinsics.json").read_text())["devices"]


def camera(s, shape):
    h, w = shape
    d = intr[s["phone"]]
    # Calibration stored landscape; released evaluation PNGs are portrait.
    W, H = d["image_width"], d["image_height"]
    fx, fy, cx, cy = [d[k] for k in ("fx", "fy", "cx", "cy")]
    if h > w:
        W, H, fx, fy, cx, cy = H, W, fy, fx, H - 1 - cy, cx
    cw, ch = round(0.61 * W), round(0.61 * H)
    return np.array(
        [
            [fx * w / cw, 0, (cx - (W - cw) // 2 + 0.5) * w / cw - 0.5],
            [0, fy * h / ch, (cy - (H - ch) // 2 + 0.5) * h / ch - 0.5],
            [0, 0, 1],
        ]
    )


def poses(s, delay, n, cache):
    z = np.genfromtxt(cache / s["imu"], delimiter=",", names=True)
    t = (z["time_us"] - z["time_us"][z["flag"] == 1].item()) * 1e-6
    duration = 1 / int(s["blur"].split("_")[-1].split(".")[0])
    edges = np.linspace(delay / 1000, delay / 1000 + duration, n)
    assert t[0] <= edges[0] and t[-1] >= edges[-1]
    # Integrate the native irregular gyro samples, then interpolate on uniform exposure knots.
    knots = np.unique(np.r_[edges, t[(t > edges[0]) & (t < edges[-1])]])
    rates = np.stack([np.interp(knots, t, z[k]) for k in ["wx", "wy", "wz"]], -1)
    increments = Rotation.from_rotvec(
        0.5 * (rates[:-1] + rates[1:]) * np.diff(knots)[:, None]
    ).as_matrix()
    cumulative = [np.eye(3)]
    for v in increments:
        cumulative.append(cumulative[-1] @ v)
    R = np.array(cumulative)[np.searchsorted(knots, edges)]
    return R[n // 2].T @ R


def hom(R, K, A):
    return K @ A @ R @ A.T @ np.linalg.inv(K)


def gdn_field(homographies, shape):
    """GyroDeblurNet's 16-channel field from 9 equally spaced poses of the same exposure."""
    poses = torch.linalg.inv(homographies.cpu().double())  # GDN maps the other way (checked)
    idx = torch.linspace(0, len(poses) - 1, 9).round().long()
    h, w = shape
    ys, xs = torch.meshgrid(torch.arange(0, h, 2.0, dtype=torch.float64),
                            torch.arange(0, w, 2.0, dtype=torch.float64),
                            indexing="ij")  # fmt: skip
    src = torch.stack([xs, ys, torch.ones_like(xs)], -1)
    moved = torch.einsum("kij,hwj->khwi", poses[idx], src)
    pts = moved[..., :2] / moved[..., 2:]
    return torch.cat([pts[i + 1] - pts[i] for i in range(8)], -1).permute(2, 0, 1).float()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gdn", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cases", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    model, official = Restorer(args.checkpoint), official_model(args.gdn)
    cal = json.loads((records / "gimbal-calibration.json").read_text())
    samples = [
        s
        for s in json.loads((records / "gimbal-manifest.json").read_text())["samples"]
        if s["split"] == "test"
    ]
    if args.cases and set(args.cases) - {s["scene"] for s in samples}:
        p.error("unknown case")
    with args.output.open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "method", "psnr", "ssim"])
        for s in samples:
            if args.cases and s["scene"] not in args.cases:
                continue
            im = read_rgb(args.dataset / s["blur"])
            ref = read_rgb(args.dataset / s["gt"])
            h, w = im.shape[:2]
            y = pad(linear_tensor(im).pow(2.2)[None], (0, (-w) % 8, 0, (-h) % 8), mode="replicate")[
                0
            ]
            par = cal[s["phone"]]
            rot = poses(s, par["delay"], 81, args.dataset)
            mats = hom(
                rot.transpose(0, 2, 1) if par["inverse"] else rot,
                camera(s, (h, w)),
                np.array(par["axis"]),
            ).astype("f")
            field = gdn_field(torch.from_numpy(mats), y.shape[-2:]).to(y)
            mask_image = np.rint(255 * y.permute(1, 2, 0).cpu().numpy()).astype("uint8")
            _, initial, base = model._hybrid_linear(y, mask_image, field, mats)
            trees = model._tree_finish(y, initial, base, mats)
            for name, v in [
                ("gdn", predict(official, y, field)),
                ("hybrid", base),
                ("physics", trees),
            ]:
                a = v[:, :h, :w].permute(1, 2, 0).cpu().numpy().clip(0, 1)
                score = metrics(np.rint(255 * a ** (1 / 2.2)).astype("uint8"), ref)
                writer.writerow([s["scene"], name, score["psnr"], score["ssim"]])
            f.flush()


if __name__ == "__main__":
    main()
