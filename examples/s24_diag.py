#!/usr/bin/env python3
"""019 §24 CPU diagnostics (descriptive, no tuning; CPU only).

    python examples/s24_diag.py colour --runs R20_RUN_DIR   # (a) dark-region colour / undershoot
    python examples/s24_diag.py streaks                      # (b) 005 input streaks vs our H's PSF
    python examples/s24_diag.py assoc --runs DIR --scenes S… # blob ↔ clipped-highlight association

Outputs are B6-encoded PNGs (clip, ** 1/2.2, ×255), decoded back to linear here; y is linear.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from r_eval import SHAPE  # noqa: E402
from r_factorial import AXES  # noqa: E402
from r_gyroblur_real import load  # noqa: E402
from r_gyroblur_real import operator as own_operator  # noqa: E402

PREP = Path("data/GyroBlur-Real-prep")
OUT = Path("reports/s24-t1/diag.json")
LOWPASS, DARK_Q, BLACK = 15, 0.2, 0.004
CLIP, BLOB_Y = 0.98, 0.05
CTRL = (0.6, 0.9)  # bright unclipped control band (auditor, edge confound)


def linear_y(scene):
    return np.asarray(Image.open(PREP / f"{scene}.png").convert("RGB"), np.float64) / 255


def linear_out(runs, scene, arm):
    return (
        np.asarray(Image.open(runs / f"{scene}_{arm}.png").convert("RGB"), np.float64) / 255
    ) ** 2.2


def axis(weights, ys, xs):
    """Principal length (sqrt(12 λ_max): a uniform segment's length), direction (deg), width."""
    w = weights / weights.sum()
    cov = np.cov(np.stack([ys, xs]), aweights=w)
    ev, vec = np.linalg.eigh(cov)
    d = vec[:, -1]
    return (
        float(np.sqrt(12 * ev[-1])),
        float(np.degrees(np.arctan2(d[0], d[1])) % 180),
        float(np.sqrt(12 * max(ev[0], 0))),
    )


def psf(op, shape, cy, cx):
    delta = torch.zeros(3, *shape)
    delta[:, cy, cx] = 1
    k = op.forward(delta)[0].numpy()
    ys, xs = np.nonzero(k > k.max() * 1e-3)
    return axis(k[ys, xs], ys.astype(float), xs.astype(float))


def update(key, value):
    record = json.loads(OUT.read_text()) if OUT.exists() else {}
    record[key] = value
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n")


def colour(args):
    res = {
        "lowpass_sigma_px": LOWPASS,
        "dark_quantile": DARK_Q,
        "black_linear": BLACK,
        "scenes": {},
    }
    for scene in ("014", "027"):
        y = linear_y(scene)
        lp = lambda a: np.stack([ndimage.gaussian_filter(a[..., c], LOWPASS) for c in range(3)], -1)  # noqa: E731
        ly = lp(y)
        lum = ly.mean(-1)
        dark = lum < np.quantile(lum, DARK_Q)
        row = {"dark_px": int(dark.sum()), "y_mean_rgb": ly[dark].mean(0).tolist()}
        for arm in ("b6", "single", "t1", "t4"):
            x = linear_out(args.runs, scene, arm)
            row[arm] = {"mean_rgb": lp(x)[dark].mean(0).tolist(),
                        "near_black_frac": float((x[dark] < BLACK).mean())}  # fmt: skip
        res["scenes"][scene] = row
    update("colour", res)
    print(json.dumps(res, indent=1))


def streaks(_args):
    scene = "005"
    meta, y = load(PREP, scene, torch.device("cpu"))
    op = own_operator(meta, AXES, SHAPE, torch.device("cpu"))[0]
    lum = linear_y(scene).mean(2)
    tophat = lum - ndimage.grey_opening(lum, size=(9, 9))
    lab, n = ndimage.label(tophat > 0.15)
    rows = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(ys) < 40:
            continue
        length, angle, width = axis(np.ones(len(ys)), ys.astype(float), xs.astype(float))
        if length / width > 4:
            cy, cx = int(ys.mean()), int(xs.mean())
            hl, ha, hw = psf(op, y.shape[1:], cy, cx)
            rows.append({"yx": [cy, cx], "streak": [length, angle, width], "h_psf": [hl, ha, hw]})
    res = {"scene": scene, "tophat": 0.15, "min_area": 40, "min_elongation": 4, "rows": rows}
    update("streaks_005", res)
    print(len(rows), "streaks")


def assoc(args):
    """Pre-registered (see doc): blob = output lum < BLACK and y lum > BLOB_Y; ratio = blob fraction
    inside the dilation (radius = H-PSF length at the image centre) of clipped components (y max
    channel ≥ CLIP) over the fraction outside it."""
    res = {}
    for scene in args.scenes:
        meta, yt = load(PREP, scene, torch.device("cpu"))
        op = own_operator(meta, AXES, SHAPE, torch.device("cpu"))[0]
        h, w = yt.shape[1:]
        radius = psf(op, (h, w), h // 2, w // 2)[0]
        y = linear_y(scene)
        peak = y.max(2)
        r = int(round(radius))
        disk = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r

        def grow(m, disk=disk):
            return ndimage.binary_dilation(m, structure=disk) if m.any() else m

        near = grow(peak >= CLIP)
        ctrl = grow((peak >= CTRL[0]) & (peak < CTRL[1])) & ~near  # bright, unclipped edges
        rest = ~near & ~ctrl
        row = {"psf_len_px": radius, "clipped_frac": float((peak >= CLIP).mean()),
               "near_frac": float(near.mean()), "ctrl_frac": float(ctrl.mean()),
               "outside_frac": float((~near).mean()), "rest_frac": float(rest.mean())}  # fmt: skip
        small = min(row["outside_frac"], row["ctrl_frac"], row["rest_frac"]) < 0.01
        row["undetermined"] = bool(row["near_frac"] > 0.9 or small)
        for arm in args.arms:
            x = linear_out(args.runs, scene, arm)
            blob = (x.mean(2) < BLACK) & (y.mean(2) > BLOB_Y)

            def frac(m, blob=blob):
                return float(blob[m].mean()) if m.any() else float("nan")

            def ratio(a, b):
                return a / b if b > 0 else float("inf")

            inside, outside, in_ctrl, in_rest = frac(near), frac(~near), frac(ctrl), frac(rest)
            row[arm] = {"blob_frac": float(blob.mean()), "inside": inside, "outside": outside,
                        "ratio_clip": ratio(inside, outside), "ctrl": in_ctrl, "rest": in_rest,
                        "ratio_ctrl": ratio(in_ctrl, in_rest)}  # fmt: skip
        res[scene] = row
        print(scene, "undetermined" if row["undetermined"] else "", flush=True)
    update(f"assoc_{args.tag}", res)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("colour")
    c.add_argument("--runs", type=Path, required=True)
    sub.add_parser("streaks")
    a = sub.add_parser("assoc")
    a.add_argument("--runs", type=Path, required=True)
    a.add_argument("--scenes", nargs="+", required=True)
    a.add_argument("--arms", nargs="+", default=["single"])
    a.add_argument("--tag", required=True)
    args = parser.parse_args()
    {"colour": colour, "streaks": streaks, "assoc": assoc}[args.mode](args)


if __name__ == "__main__":
    main()
