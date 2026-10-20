#!/usr/bin/env python3
"""019 §16 local smoke (engineering, bug-fix-only): reference rows for the monitor curves.

A (frozen s13A, no refiner) on the same monitor caches as MonitorEval: S50 psnr/ssim; R20 reblur
rms + NIQE-MATLAB / TopIQ; and B6 on the same R20 scenes (its output reblurred through our H).
Same metric code and encoding as MonitorEval. CPU (NIQE-MATLAB is float64).

    python examples/s16_smoke_baseline.py --s S50.pt --r R20.pt --gdn GDN --out FILE.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import r_eval  # noqa: E402
from r_gyroblur_real import b6_field  # noqa: E402

from gyrorestore import gyrodeblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402


def r_scores(images, cache, metrics):
    out = {"reblur": [], **{n: [] for n in metrics}}
    for x, c in zip(images, cache, strict=True):
        x = x.float().clamp(0, 1)
        op = MotionBlur(c["h"], c["w"], tuple(x.shape[-2:]))
        m = c["support"][None].expand(3, -1, -1)
        out["reblur"].append(
            float(((op.forward(x) - c["y"]) * m).square().sum().div(m.sum()).sqrt())
        )
        t = (
            ((x ** (1 / 2.2)) * 255).to(torch.uint8).float().div(255)[None]
        )  # B6's save, as MonitorEval
        for n, f in metrics.items():
            out[n].append(float(f(t)))
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s", type=Path, required=True)
    parser.add_argument("--r", type=Path, required=True)
    parser.add_argument("--gdn", required=True)
    parser.add_argument("--data", type=Path, default=r_eval.DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import pyiqa

    metrics = {"niqe": pyiqa.create_metric("niqe_matlab", device="cpu"),
               "topiq": pyiqa.create_metric("topiq_nr", device="cpu")}  # fmt: skip
    s = torch.load(args.s, weights_only=False)
    rows = [gyroblur_metrics(c["x_k"].float(), c["x"]) for c in s]
    psnr, ssim = (float(np.mean([r[k] for r in rows])) for k in ("psnr_db", "ssim"))
    out = {"A_s50": {"psnr": psnr, "ssim": ssim, "n": len(rows)}}
    r = torch.load(args.r, weights_only=False)
    out["A_r20"] = r_scores([c["x_k"] for c in r], r, metrics)
    gdn = gyrodeblur.load_network(args.gdn, device="cpu")
    b6 = []
    for c in r:
        meta, y = r_eval.load(args.data, c["scene"], torch.device("cpu"))
        with torch.no_grad():
            b6.append(gyrodeblur.predict(gdn, y, b6_field(meta, torch.device("cpu"))).cpu())
    out["B6_r20"] = r_scores(b6, r, metrics)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
