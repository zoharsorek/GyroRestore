"""Time the three released synthetic configurations using one official GDN on one T4."""

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from evaluate import read_rgb
from paper_results import bytes_rgb, official_model

from gyrorestore.cuda import CudaRestorer
from gyrorestore.initializer import predict


@torch.inference_mode()
def run(args):
    if "T4" not in torch.cuda.get_device_name():
        raise ValueError("The paper timing protocol requires a T4")
    torch.set_num_threads(3)
    model = CudaRestorer(args.checkpoint)
    model.net = official_model(args.gdn, device="cuda")

    def baseline(image, field):
        f = torch.from_numpy(np.ascontiguousarray(field.transpose(2, 0, 1))).cuda()
        y = torch.from_numpy(image).permute(2, 0, 1).cuda().float() / 255
        return bytes_rgb(predict(model.net, y, f))

    arms = {
        "gdn": baseline,
        "core": lambda y, f: model.synthetic(y, f, before_trees=True),
        "trees": model.synthetic,
    }
    orders = list(itertools.permutations(arms))
    with args.output.open("x", newline="") as output:
        columns = ["frame", "order", *[key + "_ms" for key in arms]]
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for i in range(1, 641):
            name = f"{i:06d}"
            image = read_rgb(args.test / "avg_blur" / (name + ".png")).copy()
            field = np.load(args.test / "camera_motion_field" / (name + ".npy"))
            if i == 1:
                for arm in arms.values():
                    arm(image, field)
            order = orders[(i - 1) % len(orders)]
            row = {"frame": name, "order": "/".join(order)}
            for key in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                arms[key](image, field)
                torch.cuda.synchronize()
                row[key + "_ms"] = 1000 * (time.perf_counter() - start)
            writer.writerow(row)
            output.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gdn", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    run(parser.parse_args())
