"""Evaluate the two missing core controls and equal-input released-field inversion comparison."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from gyrovd_cuda import CudaRestorer
from paper_results import official_model
from PIL import Image
from scalar_source import atomic_json, source_input
from skimage.metrics import structural_similarity
from trajectory_control import normalize_length, pixels

from gyrorestore.initializer import predict


def display_psnr(output, target):
    def encode(x):
        return (x.cpu().clamp(0, 1).pow(1 / 2.2) * 255).floor().double()

    mse = (encode(output) - encode(target)).square().mean()
    return float(10 * torch.log10(255**2 / mse))


@torch.inference_mode()
def run(args):
    primary = CudaRestorer(args.models / "hybrid-selected.pt")
    official = official_model(args.models / "synthetic.pth", device="cuda")
    weights = torch.tensor(json.loads(args.color.read_text()), device="cuda", dtype=torch.float32)
    boxes = json.loads((args.records / "s77-e1-prep/crops.json").read_text())["boxes"]
    with (args.records / "s77-released-field.csv").open() as f:
        assert all(int(row["score_pixels"]) == 192**2 for row in csv.DictReader(f))
    with (args.records / "trajectory-donors.csv").open() as f:
        donors = list(csv.DictReader(f))
    assert [int(r["frame"]) for r in donors] == list(range(1, 641))
    for row in donors:
        i = int(row["frame"])
        path = args.output / f"{i:06}.json"
        if path.exists():
            continue
        obs, field, h = source_input(args.data, i)
        ref = np.array(Image.open(args.data / f"sharp/{i:06}.png"))
        y = torch.from_numpy(obs.copy()).cuda().permute(2, 0, 1).float() / 255
        f = torch.from_numpy(field).cuda()
        initial = predict(primary.net, y, f).clamp(0, 1)
        color = torch.einsum("chw,cd->dhw", initial, weights[1:]) + weights[0, :, None, None]
        donor = np.load(args.data / "geometry" / f"{int(row['donor']):06}.npy")
        wrong = primary._correct_initial(y, initial, obs, normalize_length(h, donor))
        results = {}
        for name, output in (
            ("initializer", initial),
            ("color", (initial + color.clamp(-0.035, 0.035)).clamp(0, 1)),
            ("donor_core", wrong),
        ):
            img = pixels(output)
            results[name] = [
                float(10 * np.log10(255**2 / np.mean((img.astype(float) - ref) ** 2))),
                float(structural_similarity(img, ref, channel_axis=2, data_range=255)),
            ]
        top, left = boxes[str(i)]
        obs_crop = y[:, top : top + 384, left : left + 384].contiguous()
        field_crop = f[:, top // 2 : top // 2 + 192, left // 2 : left // 2 + 192].contiguous()
        pred = predict(official, obs_crop, field_crop)
        target = (
            torch.from_numpy(ref[top + 96 : top + 288, left + 96 : left + 288].copy())
            .permute(2, 0, 1)
            .float()
            / 255
        )
        results["gdn_crop_display"] = display_psnr(pred[:, 96:288, 96:288], target)
        atomic_json(path, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "models", "records", "color", "output"):
        cli.add_argument(arg, type=Path)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(cli.parse_args())
