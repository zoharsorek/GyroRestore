"""Prepare a randomized, offline GyroBlur-Real-S comparison for one independent reader."""

import argparse
import csv
import json
import random
import secrets
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore.real import geometry
from gyrorestore.sharpen import apply, maps_from_poses

ROOT = Path(__file__).resolve().parents[1]


def prepare(predictions, metadata, output, key):
    if output.exists() or key.exists() or key.resolve().is_relative_to(output.resolve()):
        raise ValueError("Choose a new packet directory and a separate new answer-key path.")
    with (ROOT / "benchmarks/gyroblur-real.csv").open() as stream:
        scenes = sorted({row["scene"] for row in csv.DictReader(stream)})
    assert len(scenes) == 99
    seed = secrets.randbits(128)
    rng = random.Random(seed)
    rng.shuffle(scenes)
    sides = ["A"] * 49 + ["B"] * 49 + [rng.choice(["A", "B"])]
    rng.shuffle(sides)
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    for idx, (scene, side) in enumerate(zip(scenes, sides, strict=True), 1):
        h, w, _ = geometry(json.loads((metadata / f"{scene}.json").read_text()))
        maps = maps_from_poses(h.numpy(), w.numpy(), (1000, 760))
        for letter in ("A", "B"):
            method = "hybrid" if letter == side else "gdn"
            with Image.open(predictions / scene / f"{method}.png") as im:
                rgb = np.array(im.convert("RGB"))
            if rgb.shape != (1000, 760, 3):
                raise ValueError(f"Unexpected display image dimensions for {scene}")
            Image.fromarray(apply(rgb, maps)).save(
                output / f"{idx:03}{letter}.png", compress_level=1
            )
    token = secrets.token_hex(8)
    html = Path(__file__).with_suffix(".html").read_text().replace("PACKET_ID", token)
    (output / "index.html").write_text(html)
    with key.open("x") as f:
        json.dump(dict(packet=token, seed=seed, scenes=scenes, hybrid_side=sides), f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "metadata", "output", "key"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    prepare(args.predictions, args.metadata, args.output, args.key)
