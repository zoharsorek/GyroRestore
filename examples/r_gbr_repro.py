#!/usr/bin/env python3
"""Gate R-paper: can we reproduce GyroDeblurNet's published GyroBlur-Real-S NIQE 4.47 / TOPIQ 0.548?

PROTOCOL: 002 Amendment 8, committed before any output of this script. B6 only (+ B0 for
context); no arm of ours, no selection of anything ours uses.

  Why       our port of B6's released real-data path scores NIQE 6.98 / TopIQ 0.326 (A6),
            far from the paper's Table 1. real_data/test.py's process_raw_blurry computes the
            DNG demosaic and DISCARDS it; the network then reads ./blurry.png from the working
            directory. So the paper's input may have been the PNG shipped in each scene folder.
  Inputs    all 99 downloaded scenes (083 is absent from the authors' folder), three variants:
              raw       the A6 prep (DNG decode as process_raw_blurry, 760 x 1000), /255
              png       shipped blurry.png, rot90 k=3, crop [0:4000, 0:3040], cv2 Lanczos to
                        760 x 1000, uint8, /255 (what test.py literally feeds if ./blurry.png
                        is the shipped file run through process_raw_blurry's geometry)
              png-lin   the same, linearised ((/255) ** 2.2) before the network
            The png geometry is staged on a CPU runtime (lossless PNG; same arrays).
            Orientation check (no choice made): Pearson correlation of the png and raw luma
            for k=3 and k=1, reported per scene.
  B6        official GyroBlur-Synth checkpoint, field from r_gyroblur_real.b6_field (A6 port).
  Encode    as test.py saves: (clip ** (1/2.2)) x 255 truncated, for B6 and B0 (--save_blur).
  Metrics   pyiqa 0.1.16 on the saved 760 x 1000 uint8: niqe, niqe_matlab, brisque,
            brisque_matlab, topiq_nr (KonIQ). A metric that fails to load is recorded, not
            replaced.
  Gate      reproduced if some variant x NIQE implementation gives |mean NIQE - 4.47| <= 0.30
            AND its TOPIQ |mean - 0.548| <= 0.030; the first such variant in the order raw,
            png, png-lin (NIQE: niqe, then niqe_matlab) becomes the input and metric
            convention for every later GyroBlur-Real score, for every arm. Otherwise: the
            "unresolved discrepancy" label (002 section 2.1), and only same-pipeline
            head-to-head results are reported. The tolerance is set before any output.

    python examples/r_gbr_repro.py --stage --prep DIR --shipped DIR --staged DIR   # CPU runtime
    python examples/r_gbr_repro.py --run --prep DIR --staged DIR --gdn CKPT --out DIR  # T4
    python examples/r_gbr_repro.py --summarise ROWS.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from r_gyroblur_real import b6_field, encode  # noqa: E402

from gyrorestore import gyrodeblur  # noqa: E402
from gyrorestore.data import listing

VARIANTS = ("raw", "png", "png-lin")
METRICS = ("niqe", "niqe_matlab", "brisque", "brisque_matlab", "topiq_nr")
PAPER, TOL = {"niqe": 4.47, "topiq_nr": 0.548}, {"niqe": 0.30, "topiq_nr": 0.030}


def shipped(path, k):
    import cv2

    rgb = np.asarray(Image.open(path).convert("RGB"))
    out = np.ascontiguousarray(np.rot90(rgb, k=k))[0:4000, 0:3040, :]
    return cv2.resize(src=out, dsize=(760, 1000), interpolation=cv2.INTER_LANCZOS4)


def luma_corr(a, b):
    a, b = (x.astype(np.float64).mean(-1).ravel() for x in (a, b))
    return float(np.corrcoef(a, b)[0, 1])


def stage(args):
    """CPU runtime: the png variant (lossless PNG) and the orientation check, per scene."""
    args.staged.mkdir(parents=True, exist_ok=True)
    for meta_path in sorted(listing(args.prep.glob("*.json"))):
        scene = meta_path.stem
        raw = np.asarray(Image.open(args.prep / f"{scene}.png").convert("RGB"))
        source = args.shipped / scene / "blurry.png"
        png = shipped(source, 3)
        Image.fromarray(png).save(args.staged / f"{scene}.png")
        corr = {"corr_k3": luma_corr(png, raw), "corr_k1": luma_corr(shipped(source, 1), raw)}
        (args.staged / f"{scene}.json").write_text(json.dumps(corr) + "\n")
        print("STAGED", scene, json.dumps(corr), flush=True)


def run(args):
    import pyiqa

    device = torch.device("cuda")
    gdn = gyrodeblur.load_network(args.gdn, device="cuda")
    metrics, failed = {}, {}
    for m in METRICS:
        try:
            metrics[m] = pyiqa.create_metric(m, device=device)
        except Exception as error:  # noqa: BLE001 - recorded, not replaced
            failed[m] = repr(error)
    print("METRICS", json.dumps({"loaded": list(metrics), "failed": failed}), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for meta_path in sorted(listing(args.prep.glob("*.json"))):
        scene = meta_path.stem
        meta = json.loads(meta_path.read_text())
        raw = np.asarray(Image.open(args.prep / f"{scene}.png").convert("RGB"))
        png = np.asarray(Image.open(args.staged / f"{scene}.png").convert("RGB"))
        row = {"scene": scene} | json.loads((args.staged / f"{scene}.json").read_text())
        field = b6_field(meta, device)
        for variant, rgb in (("raw", raw), ("png", png), ("png-lin", png)):
            y = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(device)
            if variant == "png-lin":
                y = y**2.2
            b6 = gyrodeblur.predict(gdn, y, field)
            for arm, image in (("b0", y), ("b6", b6)):
                encoded = encode(image)
                if scene in args.keep:
                    Image.fromarray(encoded).save(args.out / f"{scene}_{variant}_{arm}.png")
                t = torch.from_numpy(encoded).permute(2, 0, 1)[None].float().div(255).to(device)
                with torch.no_grad():
                    row[f"{variant}_{arm}"] = {m: float(f(t)) for m, f in metrics.items()}
        print("ROW", json.dumps(row), flush=True)


def summarise(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    out = {"scenes": len(rows),
           "corr_k3_median": float(np.median([r["corr_k3"] for r in rows])),
           "corr_k1_median": float(np.median([r["corr_k1"] for r in rows]))}  # fmt: skip
    for key in (f"{v}_{a}" for v in VARIANTS for a in ("b0", "b6")):
        out[key] = {m: float(np.mean([r[key][m] for r in rows])) for m in rows[0][key]}
    gate = None
    for variant in VARIANTS:
        for niqe in ("niqe", "niqe_matlab"):
            means = out[f"{variant}_b6"]
            if gate is None and niqe in means and "topiq_nr" in means:
                near = (abs(means[niqe] - PAPER["niqe"]) <= TOL["niqe"],
                        abs(means["topiq_nr"] - PAPER["topiq_nr"]) <= TOL["topiq_nr"])  # fmt: skip
                if all(near):
                    gate = {"variant": variant, "niqe_impl": niqe}
    out["gate"] = gate or "unresolved discrepancy"
    print(json.dumps(out, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--staged", type=Path)
    parser.add_argument("--summarise")
    parser.add_argument("--prep", type=Path)
    parser.add_argument("--shipped", type=Path)
    parser.add_argument("--gdn")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--keep", nargs="*", default=["001", "050", "100"])
    args = parser.parse_args()
    if args.stage:
        stage(args)
    elif args.run:
        run(args)
    else:
        summarise(args.summarise)


if __name__ == "__main__":
    main()
