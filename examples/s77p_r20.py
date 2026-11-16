#!/usr/bin/env python3
"""019 §77p R20: the trained §77p prior (P0) on the 20 real R20 scenes, then a blind three-way
gallery P0 / §70 current8 / cached GyroDeblurNet in the §73 G2 layout, plus catch items.

restore  P0 (best-step=001400, CG 20 as trained) on each §70 scene's saved inputs: y, poses/masses,
         data_support (support ∧ ¬light_y) and σ, exactly as §70 current8 used them. Gate first: the
         untrained model with converged CG (1500, 1e-6) must reproduce §70's eight_tight.png on
         scene 002 within mean |Δ| ≤ 1/255 (uint8), else stop.
gallery  items = the 20 scenes + N_CATCH catch items (one arm shown in all three panels), in a
         seeded order (rng "s77p-r20-items"), labelled I01..; per item the blurry input then A/B/C
         (per-item seeded order), full frame plus the §73 G2 zooms. Key to the SSD, its sha256
         printed and committed before the page is shown.

    python examples/s77p_r20.py restore --ckpt CKPT --out DIR [--device mps]
    python examples/s77p_r20.py gallery --out DIR --page DIR
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from r_gyroblur_real import encode  # noqa: E402
from s73_g2 import S70, ZOOM, zooms  # noqa: E402

ARMS = ("p0", "eight_tight", "gdn_cached")
N_CATCH = 4
GATE = 1.0  # mean |Δ| in uint8 units vs §70 eight_tight


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(model, d, dev, converged=False):
    from gyrorestore.operator import MotionBlur

    y = d["y"].float().to(dev)
    op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev),
                    tuple(y.shape[-2:]), cache_entries=160_000_000)  # fmt: skip
    mask = d["data_support"].to(dev)[None].expand_as(y).float()
    steps, rtol = model.cg_steps, model.rtol
    if converged:
        model.cg_steps, model.rtol, model.early_stop = 1500, 1e-6, True
    try:
        with torch.no_grad():
            img, conv = model(y, float(d["sigma"]), op, mask)
    finally:
        model.cg_steps, model.rtol, model.early_stop = steps, rtol, False
    return img.cpu(), sum(not c for c in conv)


def mean_abs(enc, path):
    old = np.asarray(Image.open(path).convert("RGB"), np.float64)
    return float(np.abs(enc.astype(np.float64) - old).mean())


def do_restore(args):
    from gyrorestore.training.configs.s77p.prior import get_config
    from gyrorestore.training.lightning_modules.unrolled_module import build_model

    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = get_config().model
    scenes = json.loads((S70 / "plan.json").read_text())["scenes"]
    gate = out / "gate.json"
    if not gate.exists():
        init = build_model(cfg, dev).eval()
        img, bad = run(init, torch.load(S70 / scenes[0] / "inputs.pt", weights_only=True), dev,
                       converged=True)  # fmt: skip
        delta = mean_abs(encode(img), S70 / scenes[0] / "eight_tight.png")
        gate.write_text(json.dumps(dict(scene=scenes[0], mean_abs=delta, unconverged=bad)) + "\n")
        print("GATE", scenes[0], f"mean |Δ| {delta:.4f}/255 unconverged {bad}", flush=True)
        del init
    if json.loads(gate.read_text())["mean_abs"] > GATE:
        sys.exit("GATE_FAIL: the untrained model does not reproduce §70 current8")
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    model = build_model(cfg, dev)
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    model.eval()
    for scene in scenes:
        folder = out / scene
        folder.mkdir(exist_ok=True)
        if (folder / "p0.json").exists():
            continue
        t0 = time.time()
        img, bad = run(model, torch.load(S70 / scene / "inputs.pt", weights_only=True), dev)
        enc = encode(img)
        Image.fromarray(enc).save(folder / "p0.png")
        torch.save(dict(p0=img.half()), folder / "p0.pt")
        info = dict(unconverged=bad, seconds=round(time.time() - t0, 1),
                    mean_abs_vs_current8=mean_abs(enc, S70 / scene / "eight_tight.png"),
                    mean_abs_vs_gdn=mean_abs(enc, S70 / scene / "gdn_cached.png"))  # fmt: skip
        (folder / "p0.json").write_text(json.dumps(info, indent=1) + "\n")
        for f in ("p0.png", "p0.pt", "p0.json"):
            Path(f"{folder / f}.sha256").write_text(sha256(folder / f) + "\n")
        print("R20", scene, json.dumps(info), flush=True)
    print("R20_RESTORE_DONE", flush=True)


def do_gallery(args):
    out, page = Path(args.out), Path(args.page)
    (page / "strips").mkdir(parents=True, exist_ok=True)
    plan = json.loads((S70 / "plan.json").read_text())
    items = [dict(scene=s, arms=None) for s in plan["scenes"]]
    rng = random.Random("s77p-r20-items")
    items += [dict(scene=s, arms=[rng.choice(ARMS)] * 3)
              for s in rng.sample(plan["scenes"], N_CATCH)]  # fmt: skip
    rng.shuffle(items)
    key, pages = {}, []
    for i, it in enumerate(items, 1):
        name, scene = f"I{i:02d}", it["scene"]
        order = it["arms"] or random.Random(f"s77p-r20-key-{name}").sample(ARMS, 3)
        panels = dict(zip("ABC", order, strict=True))
        key[name] = dict(scene=scene, catch=it["arms"] is not None, **panels)
        src = {"p0": out / scene / "p0.png", "eight_tight": S70 / scene / "eight_tight.png",
               "gdn_cached": S70 / scene / "gdn_cached.png"}  # fmt: skip
        arrays = [np.asarray(Image.open(S70 / scene / "input.png").convert("RGB"))]
        arrays += [np.asarray(Image.open(src[a]).convert("RGB")) for a in order]
        Image.fromarray(np.concatenate([a[::2, ::2] for a in arrays], 1)).save(
            page / "strips" / f"{name}_full.png")  # fmt: skip
        names = [f"{name}_full.png"]
        for j, (zy, zx) in enumerate(zooms(scene, plan)):
            tiles = [np.kron(a[zy : zy + ZOOM, zx : zx + ZOOM], np.ones((2, 2, 1), np.uint8))
                     for a in arrays]  # fmt: skip
            Image.fromarray(np.concatenate(tiles, 1)).save(page / "strips" / f"{name}_z{j}.png")
            names.append(f"{name}_z{j}.png")
        pages.append(dict(item=name, strips=names))
    key_path = out / "blind_key.json"
    key_path.write_text(json.dumps(key, indent=1) + "\n")
    Path(f"{key_path}.sha256").write_text(sha256(key_path) + "\n")
    (page / "items.json").write_text(json.dumps(pages) + "\n")
    print("KEY_SHA256", sha256(key_path), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["restore", "gallery"])
    a.add_argument("--out", required=True)
    a.add_argument("--ckpt")
    a.add_argument("--page")
    a.add_argument("--device", default="mps")
    args = a.parse_args()
    do_restore(args) if args.mode == "restore" else do_gallery(args)


if __name__ == "__main__":
    sys.exit(main())
