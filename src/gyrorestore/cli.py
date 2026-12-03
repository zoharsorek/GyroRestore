"""Restore one full-resolution benchmark frame."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .pipeline import load_restorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="frozen hybrid-selected.pt")
    sub = parser.add_subparsers(dest="profile", required=True)
    for name, prior in [("synthetic", "field"), ("real", "metadata")]:
        p = sub.add_parser(name)
        p.add_argument("observation", type=Path)
        p.add_argument(prior, type=Path)
        p.add_argument("output", type=Path)
        if name == "synthetic":
            p.add_argument(
                "--core-only", action="store_true", help="Output the core before RGB trees."
            )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.resolve() == args.observation.resolve():
        parser.error("Choose a separate PNG output path.")
    restorer = load_restorer(args.checkpoint, args.profile)
    with Image.open(args.observation) as source:
        if source.mode != "RGB":
            parser.error("The prepared observation must be an 8-bit RGB PNG.")
        image = np.array(source)
    result = (
        restorer.synthetic(image, np.load(args.field), before_trees=args.core_only)
        if args.profile == "synthetic"
        else restorer.real(image, json.loads(args.metadata.read_text()))
    )
    Image.fromarray(result).save(args.output)


if __name__ == "__main__":
    main()
