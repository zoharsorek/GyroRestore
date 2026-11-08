#!/usr/bin/env python3
"""019 §74a: blind two-way gallery, B2 vs §70 current8, fresh |Δ|-targeted crops + 6 catch trials.

Per scene 2 crops (256², shown 2×): Δ = channel-mean |enc(B2) − enc(current8)| (uint8 domain),
15×15 box-smoothed, G2 zoom ROIs ± 64 px excluded; crop 1 at argmax Δ, crop 2 at argmax after
excluding a 256-px window around crop 1. 6 catch pairs (identical arm on both sides). Item order,
X/Y sides and catch picks seeded by rng "s74-crops". Key written to the SSD; its sha256 is recorded
in 019 before the page is shown.

    python examples/s74_pair.py --g2 DIR --page DIR
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).parent))
from s73_g2 import S70, ZOOM, zooms  # noqa: E402

CROP, MARGIN, SMOOTH, N_CATCH = 256, 64, 15, 6


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def crop_at(cy, cx, h, w):
    top = int(min(max(cy - CROP // 2, 0), h - CROP))
    left = int(min(max(cx - CROP // 2, 0), w - CROP))
    return top, left


def pick_crops(b2, cur8, scene, plan):
    delta = uniform_filter(np.abs(b2.astype(float) - cur8.astype(float)).mean(2), SMOOTH)
    h, w = delta.shape
    for zy, zx in zooms(scene, plan):
        delta[
            max(zy - MARGIN, 0) : zy + ZOOM + MARGIN, max(zx - MARGIN, 0) : zx + ZOOM + MARGIN
        ] = -1
    out = []
    for _ in range(2):
        cy, cx = np.unravel_index(np.argmax(delta), delta.shape)
        top, left = crop_at(cy, cx, h, w)
        out.append((top, left))
        delta[max(top - CROP // 2, 0) : top + CROP + CROP // 2,
              max(left - CROP // 2, 0) : left + CROP + CROP // 2] = -1  # fmt: skip
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--g2", required=True)
    a.add_argument("--page", required=True)
    args = a.parse_args()
    g2, page = Path(args.g2), Path(args.page)
    (page / "strips").mkdir(parents=True, exist_ok=True)
    plan = json.loads((S70 / "plan.json").read_text())
    rng = random.Random("s74-crops")
    items = []
    for scene in plan["scenes"]:
        imgs = dict(input=load(S70 / scene / "input.png"), b2=load(g2 / scene / "b2.png"),
                    current8=load(S70 / scene / "eight_tight.png"))  # fmt: skip
        for k, (top, left) in enumerate(pick_crops(imgs["b2"], imgs["current8"], scene, plan)):
            items.append(dict(scene=scene, crop=k, top=top, left=left, arms=["b2", "current8"]))
    for src in rng.sample(range(len(items)), N_CATCH):
        arm = rng.choice(["b2", "current8"])
        items.append(dict(items[src], arms=[arm, arm], catch=True))
    rng.shuffle(items)
    key, cache = {}, {}
    for i, it in enumerate(items, 1):
        pid = f"P{i:02d}"
        sides = list(it["arms"])
        rng.shuffle(sides)
        key[pid] = dict(scene=it["scene"], crop=it["crop"], top=it["top"], left=it["left"],
                        X=sides[0], Y=sides[1], catch=bool(it.get("catch")))  # fmt: skip
        sc = it["scene"]
        if sc not in cache:
            cache[sc] = dict(input=load(S70 / sc / "input.png"), b2=load(g2 / sc / "b2.png"),
                             current8=load(S70 / sc / "eight_tight.png"))  # fmt: skip
        t, lft = it["top"], it["left"]
        tiles = [cache[sc][n][t : t + CROP, lft : lft + CROP] for n in ("input", *sides)]
        tiles = [np.kron(x, np.ones((2, 2, 1), np.uint8)) for x in tiles]
        Image.fromarray(np.concatenate(tiles, 1)).save(page / "strips" / f"{pid}.png")
    key_path = g2 / "s74_pair_key.json"
    key_path.write_text(json.dumps(key, indent=1) + "\n")
    Path(f"{key_path}.sha256").write_text(sha256(key_path) + "\n")
    (page / "items.json").write_text(json.dumps(sorted(key)) + "\n")
    print("ITEMS", len(key), "KEY_SHA256", sha256(key_path), flush=True)


if __name__ == "__main__":
    sys.exit(main())
