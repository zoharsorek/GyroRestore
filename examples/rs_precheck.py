#!/usr/bin/env python3
"""019 §23 rolling-shutter pre-check (rule 21f6554): is the B6-proxy forward-floor residual graded
across image columns (= sensor rows after rot90 k=3)? DIAGNOSTIC only; calibration scenes only.

    python examples/rs_precheck.py --out DIR
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from r_eval import SHAPE  # noqa: E402
from r_factorial import AXES, support_of  # noqa: E402
from r_gyroblur_real import b6_field, encode, load  # noqa: E402
from r_gyroblur_real import operator as own_operator  # noqa: E402
from s_solver_check import GDN  # noqa: E402

from gyrorestore import gyrodeblur  # noqa: E402

BANDS = 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    cal = json.loads(Path("reports/gbr-splits.json").read_text())["calibration"]
    scenes = random.Random("s23-rs-precheck").sample(sorted(cal), 3)
    gdn = gyrodeblur.load_network(GDN, device=args.device)
    rows = []
    for scene in scenes:
        meta, y = load(Path("data/GyroBlur-Real-prep"), scene, device)
        op = own_operator(meta, AXES, SHAPE, device)[0]
        support = torch.from_numpy(support_of(op, y, "light_y")).to(device)
        with torch.no_grad():
            x = gyrodeblur.predict(gdn, y, b6_field(meta, device))
            r2 = (op.forward(x) - y).square().mean(0) * support
        width = r2.shape[-1]
        edges = np.linspace(0, width, BANDS + 1).astype(int)
        band = [
            float((r2[:, a:b].sum() / support[:, a:b].sum().clamp(min=1)).sqrt())
            for a, b in zip(edges, edges[1:], strict=False)
        ]
        rho = float(spearmanr(range(BANDS), band).statistic)
        rows.append({"scene": scene, "band_rms": band, "spearman": rho})
        print("ROW", json.dumps(rows[-1]), flush=True)
        img = Image.fromarray(encode(y))
        resid = (r2.sqrt() / r2.sqrt().max().clamp(min=1e-6)).cpu().numpy()
        heat = Image.fromarray((np.clip(resid * 3, 0, 1) * 255).astype(np.uint8)).convert("RGB")
        panel = Image.new("RGB", (img.width * 3, img.height))
        for i, im in enumerate((img, Image.fromarray(encode(x)), heat)):
            panel.paste(im, (i * img.width, 0))
        draw = ImageDraw.Draw(panel)
        for i in range(3):
            for e, v in zip(edges[:-1], band, strict=True):
                x0 = i * img.width + e
                draw.line([(x0, 0), (x0, img.height)], fill=(255, 0, 0))
                draw.text((2 * img.width + e + 4, 8), f"{v * 255:.1f}", fill=(255, 255, 0))
        panel.save(args.out / f"{scene}_panel.png")
    signs = [np.sign(r["spearman"]) for r in rows if abs(r["spearman"]) >= 0.6]
    confirmed = len(signs) >= 2 and len(set(signs)) == 1
    summary = {"scenes": scenes, "rows": rows, "rs_confirmed": confirmed}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY", json.dumps({"rs_confirmed": confirmed, "rho": [r["spearman"] for r in rows]}))


if __name__ == "__main__":
    main()
