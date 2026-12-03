"""Evaluate a selected profile on the released frame list and write per-frame scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore.pipeline import load_restorer


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB at {path}")
        return np.array(image)


def real_metrics(weights):
    import pyiqa

    models = {
        "topiq": pyiqa.create_metric(
            "topiq_nr",
            device="cpu",
            backbone_pretrain=False,
            pretrained_model_path=str(weights / "checkpoints/cfanet_nr_koniq_res50-9a73138b.pth"),
        ),
        "niqe": pyiqa.create_metric(
            "niqe_matlab",
            device="cpu",
            pretrained_model_path=str(weights / "pyiqa/niqe_matlab_params.mat"),
        ),
    }

    def measure(rgb):
        image = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        return [float(net(image)) for net in models.values()]

    return measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["synthetic", "real"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metric-weights", type=Path, default=Path(torch.hub.get_dir()))
    parser.add_argument(
        "--core-only", action="store_true", help="Score the synthetic core before RGB trees."
    )
    args = parser.parse_args()
    if args.core_only and args.profile != "synthetic":
        parser.error("--core-only applies to synthetic images.")
    torch.set_num_threads(3)
    model = load_restorer(args.checkpoint, args.profile)
    if args.profile == "real":
        scene_ids = [f"{i:03}" for i in range(1, 101) if i != 83]
        score = real_metrics(args.metric_weights)
        columns = ["topiq", "niqe"]
    else:
        from skimage.metrics import structural_similarity

        scene_ids = [f"{i:06}" for i in range(1, 641)]
        columns = ["psnr", "ssim"]
    with args.output.open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", *columns])
        for scene in scene_ids:
            if args.profile == "real":
                result = model.real(
                    read_rgb(args.data / f"{scene}.png"),
                    json.loads((args.data / f"{scene}.json").read_text()),
                )
                values = score(result)
            else:
                stem = scene + ".png"
                result = model.synthetic(
                    read_rgb(args.data / "avg_blur" / stem),
                    np.load(args.data / "camera_motion_field" / (scene + ".npy")),
                    before_trees=args.core_only,
                )
                ref = read_rgb(args.data / "sharp" / stem)
                err = (result.astype(np.float64) - ref) / 255
                values = [
                    -10 * np.log10(np.mean(err**2)),
                    structural_similarity(result, ref, channel_axis=2, data_range=255),
                ]
            writer.writerow([scene, *values])
            f.flush()


if __name__ == "__main__":
    main()
