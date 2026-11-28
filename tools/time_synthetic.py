"""Time paired native MPS inferences on every released GyroBlur-Synth test frame."""

import argparse
import csv
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from evaluate import read_rgb
from paper_results import bytes_rgb, linear_tensor, official_model

from gyrorestore.initializer import predict
from gyrorestore.pipeline import Restorer


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    gdn = official_model(args.gdn)
    hybrid = Restorer(args.checkpoint)

    def baseline(image, field):
        vectors = torch.from_numpy(np.ascontiguousarray(field.transpose(2, 0, 1))).to("mps")
        return bytes_rgb(predict(gdn, linear_tensor(image), vectors))

    methods = {"gdn": baseline, "hybrid": hybrid.synthetic}
    names = [f"{i:06d}" for i in range(1, 641)]
    rng = np.random.default_rng(536)
    first = rng.permutation(["gdn", "hybrid"] * 320)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        path = Path(work) / "latency.csv"
        with path.open("w", newline="") as file:
            columns = ["frame", "first", "gdn_ms", "hybrid_ms", "gdn_psnr", "hybrid_psnr"]
            writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for name, first_method in zip(names, first, strict=True):
                image = read_rgb(args.test / "avg_blur" / (name + ".png"))
                field = np.load(args.test / "camera_motion_field" / (name + ".npy"))
                reference = read_rgb(args.test / "sharp" / (name + ".png"))
                if name == names[0]:
                    for method in methods.values():
                        method(image, field)
                    torch.mps.synchronize()
                row = {"frame": name, "first": first_method}
                other = "hybrid" if first_method == "gdn" else "gdn"
                for key in (first_method, other):
                    torch.mps.synchronize()
                    start = time.perf_counter()
                    result = methods[key](image, field)
                    torch.mps.synchronize()
                    row[key + "_ms"] = 1000 * (time.perf_counter() - start)
                    mse = np.mean(((result.astype(np.float64) - reference) / 255) ** 2)
                    row[key + "_psnr"] = -10 * np.log10(mse)
                writer.writerow(row)
                file.flush()
                if int(name) % 32 == 0:
                    print(f"Timed {int(name)}/640 paired frames", flush=True)
        path.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gdn", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    run(parser.parse_args())
