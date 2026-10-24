#!/usr/bin/env python3
"""019 §24 blind R20 gallery (rules efb36d5, 0c8e421): per committed crop, one lossless strip
[blurry | B6 | A | B | C], where (A, B, C) is a seeded per-scene permutation of (single, t1, t4).
§25: --arms single t4 s2a s2b --seed s25 --key blind_key_s25.json (four-way, new seed).

    python examples/r_t1_gallery.py --runs R20_RUN_DIR --gallery R20_GALLERY_DIR --site SITE_DIR

The key goes to RUN_DIR/blind_key.json (outside the repo); its SHA-256 is printed to be committed
before the gallery is shown. The page never contains the key.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

CROPS = Path("reports/s24-t1/r20_crops.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["single", "t1", "t4"])
    parser.add_argument("--seed", default="s24")
    parser.add_argument("--key", default="blind_key.json")
    args = parser.parse_args()
    record = json.loads(CROPS.read_text())
    size = record["size"]
    key, items = {}, []
    (args.site / "strips").mkdir(parents=True, exist_ok=True)
    for scene, windows in record["yx"].items():
        if not all((args.runs / f"{scene}_{arm}.png").exists() for arm in ("b6", *args.arms)):
            continue  # partial run: only finished scenes
        order = list(args.arms)
        random.Random(f"{args.seed}-blind-key-{scene}").shuffle(order)
        key[scene] = dict(zip("ABCD", order, strict=False))
        panels = [Image.open(args.gallery / f"{scene}_blurry.png").convert("RGB"),
                  Image.open(args.runs / f"{scene}_b6.png").convert("RGB")]  # fmt: skip
        panels += [Image.open(args.runs / f"{scene}_{arm}.png").convert("RGB") for arm in order]
        for name, (y, x) in windows.items():
            strip = Image.new("RGB", (size * len(panels), size))
            for i, panel in enumerate(panels):
                strip.paste(panel.crop((x, y, x + size, y + size)), (i * size, 0))
            path = f"strips/{scene}_{name}.png"
            strip.save(args.site / path)
            items.append({"scene": scene, "crop": name, "src": path})
    (args.site / "items.json").write_text(json.dumps(items, indent=1) + "\n")
    blob = json.dumps(key, indent=1, sort_keys=True).encode()
    (args.runs / args.key).write_bytes(blob)
    print("strips", len(items), "key sha256", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
