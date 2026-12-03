"""Replay only GDN on the released observation with the original E1 crop and fields."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from s71_phase0 import gdn_field
from s77_e1 import C, geometry, load_png, psnr, split_stream

from gyrorestore import gyrodeblur, hprime, kernel_set


@torch.inference_mode()
def run(args):
    stream = split_stream(args.raw, "test")
    boxes = json.loads((args.records / "s77-e1-prep/crops.json").read_text())["boxes"]
    with (args.records / "s77-released-field.csv").open() as f:
        assert {int(r["score_pixels"]) for r in csv.DictReader(f)} == {192**2}
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    scope = torch.zeros((C, C), dtype=torch.bool)
    scope[96:288, 96:288] = True
    for case in sorted(map(int, boxes)):
        path = args.output / f"{case:06}.json"
        if path.exists():
            continue
        top, left = box = boxes[str(case)]

        def crop(folder):
            return load_png(args.images / folder / f"{case:06}.png")[
                :, top : top + C, left : left + C
            ].contiguous()

        y, x = crop("avg_blur").to(args.device), crop("sharp")
        h, _ = hprime.poses(geometry(case, box, stream))
        exact = gdn_field(SimpleNamespace(homographies=h.float()), (C, C))
        fair = kernel_set.native_field(geometry(case, box, stream, exact=False), case, top, left, C)
        result = {}
        for name, field in (("exact", exact), ("perturbed", fair)):
            pred = gyrodeblur.predict(gdn, y, field.to(args.device)).cpu()
            result[name] = psnr(pred, x, scope, True)
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "images", "records", "gdn", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--device", default="cuda")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(parser.parse_args())
