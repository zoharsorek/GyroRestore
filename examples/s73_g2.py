#!/usr/bin/env python3
"""019 §73 G2: B2 on the 20 real R20 scenes, then a blind three-way gallery (c19f607).

restore  B2 (a+b+c, box5 NLF) on each §70 scene's saved inputs (same y, poses, geometric support);
         writes b2.png (B6 gamma/uint8 encoding, as §70) and b2.pt per scene, plus the changed-scene
         count vs §70 current8 (|Δ| > 1/255 mean)
gallery  per scene: blurry input, then B2 / current8 / cached GyroDeblurNet in a seeded per-scene
         order (labels A/B/C), full frame plus fixed zooms (§70 max_grad_b6 crop; ringing_regions
         for 002/053/089; highlight_y for 014/027). The key is written to the SSD and its sha256
         recorded before the gallery is shown.

    python examples/s73_g2.py restore --out DIR [--device mps]
    python examples/s73_g2.py gallery --out DIR --page DIR
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from r_gyroblur_real import encode  # noqa: E402
from s73_b2 import restore  # noqa: E402

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402

S70 = Path("../artifacts/real-development-stages-v1")
DRUNET = Path("../weights/drunet_color.pth")
ARMS = ("b2", "eight_tight", "gdn_cached")
ZOOM = 192


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def do_restore(args):
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    scenes = json.loads((S70 / "plan.json").read_text())["scenes"]
    rows = {}
    for scene in scenes:
        folder = out / scene
        folder.mkdir(exist_ok=True)
        if (folder / "b2.json").exists():
            rows[scene] = json.loads((folder / "b2.json").read_text())
            continue
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        y = d["y"].float()
        shape = tuple(y.shape[-2:])
        op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev), shape,
                        mask=d["geometric_support"].to(dev), cache_entries=160_000_000)  # fmt: skip
        res, info = restore(y.to(dev), op, dru, d["geometric_support"], "abc", "box5")
        img = res.image.cpu()
        enc = encode(img)
        Image.fromarray(enc).save(folder / "b2.png")
        torch.save(dict(b2=img.half()), folder / "b2.pt")
        old = np.asarray(Image.open(S70 / scene / "eight_tight.png").convert("RGB"), np.float64)
        delta = float(np.abs(enc.astype(np.float64) - old).mean())
        info |= dict(converged=all(s.converged for s in res.solves), mean_abs_vs_current8=delta)
        (folder / "b2.json").write_text(json.dumps(info, indent=1) + "\n")
        for f in ("b2.png", "b2.pt", "b2.json"):
            Path(f"{folder / f}.sha256").write_text(sha256(folder / f) + "\n")
        rows[scene] = info
        print(f"G2 {scene} Δ vs current8 {info['mean_abs_vs_current8']:.2f}/255 "
              f"irls<0.5 {info.get('irls_share_below_half', 0):.4f}", flush=True)  # fmt: skip
    changed = sum(r["mean_abs_vs_current8"] > 1 for r in rows.values())
    summary = dict(scenes=rows, changed_vs_current8=changed, threshold="mean |Δ| > 1/255")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("G2_RESTORE_DONE changed", changed, "/", len(rows), flush=True)


def zooms(scene, plan):
    crops = plan["crops"]["yx"][scene]
    out = [tuple(crops["max_grad_b6"])]
    if scene in plan["ringing_regions"]:
        out.append(tuple(plan["ringing_regions"][scene]))
    if scene in ("014", "027") and "highlight_y" in crops:
        out.append(tuple(crops["highlight_y"]))
    return out


def do_gallery(args):
    out, page = Path(args.out), Path(args.page)
    (page / "strips").mkdir(parents=True, exist_ok=True)
    plan = json.loads((S70 / "plan.json").read_text())
    key, pages = {}, []
    for scene in plan["scenes"]:
        imgs = {"b2": out / scene / "b2.png", "eight_tight": S70 / scene / "eight_tight.png",
                "gdn_cached": S70 / scene / "gdn_cached.png"}  # fmt: skip
        order = list(ARMS)
        random.Random(f"s73-g2-key-{scene}").shuffle(order)
        key[scene] = dict(zip("ABC", order, strict=True))
        arrays = [np.asarray(Image.open(S70 / scene / "input.png").convert("RGB"))]
        arrays += [np.asarray(Image.open(imgs[a]).convert("RGB")) for a in order]
        full = np.concatenate([a[::2, ::2] for a in arrays], 1)
        Image.fromarray(full).save(page / "strips" / f"{scene}_full.png")
        names = [f"{scene}_full.png"]
        for i, (zy, zx) in enumerate(zooms(scene, plan)):
            tiles = [np.kron(a[zy : zy + ZOOM, zx : zx + ZOOM], np.ones((2, 2, 1), np.uint8))
                     for a in arrays]  # fmt: skip
            Image.fromarray(np.concatenate(tiles, 1)).save(page / "strips" / f"{scene}_z{i}.png")
            names.append(f"{scene}_z{i}.png")
        pages.append(dict(scene=scene, strips=names))
    key_path = out / "blind_key.json"
    key_path.write_text(json.dumps(key, indent=1) + "\n")
    Path(f"{key_path}.sha256").write_text(sha256(key_path) + "\n")
    (page / "scenes.json").write_text(json.dumps(pages) + "\n")
    print("KEY_SHA256", sha256(key_path), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["restore", "gallery"])
    a.add_argument("--out", required=True)
    a.add_argument("--page")
    a.add_argument("--device", default="mps")
    args = a.parse_args()
    do_restore(args) if args.mode == "restore" else do_gallery(args)


if __name__ == "__main__":
    sys.exit(main())
