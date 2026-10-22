#!/usr/bin/env python3
"""R20 visual gallery: blurry input, B6 (GyroDeblurNet), ours (pretrained DRUNet, DPIR, gB, own H).

Saves B6-encoded PNGs (r_gyroblur_real.encode) plus per-image TopIQ / NIQE to OUT/rows.jsonl.
Visual only: no rule reads these rows (the §20 rows are the record).

    python examples/r_gallery.py --out DIR
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from gamma_wrap import ARMS, dpir  # noqa: E402
from r_eval import SHAPE, SPLITS, nr_metrics  # noqa: E402
from r_factorial import AXES, support_of  # noqa: E402
from r_gyroblur_real import b6_field, encode, load  # noqa: E402
from r_gyroblur_real import operator as own_operator  # noqa: E402
from s_solver_check import DRUNET, GDN  # noqa: E402

from gyrorestore import gyrodeblur  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    pre = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    gdn = gyrodeblur.load_network(GDN, device=args.device)
    metrics = nr_metrics(torch.device("cpu"))
    for scene in json.loads(SPLITS.read_text())["monitor"]:
        if (args.out / f"{scene}_ours.png").exists():
            continue
        meta, y = load(Path("data/GyroBlur-Real-prep"), scene, device)
        own = own_operator(meta, AXES, SHAPE, device)[0]
        ours, _ = dpir(y, own, support_of(own, y, "light_y"), pre, ARMS["gB"])
        with torch.no_grad():
            b6 = gyrodeblur.predict(gdn, y, b6_field(meta, device))
        row = {"scene": scene}
        for name, image in (("blurry", y), ("b6", b6), ("ours", ours)):
            pixels = encode(image)
            Image.fromarray(pixels).save(args.out / f"{scene}_{name}.png")
            t = torch.from_numpy(pixels).permute(2, 0, 1)[None].float().div(255)
            with torch.no_grad():
                row[name] = {m: float(f(t)) for m, f in metrics.items()}
        with open(args.out / "rows.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print("ROW", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
