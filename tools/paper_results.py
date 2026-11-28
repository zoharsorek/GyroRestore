"""Regenerate all main-paper image comparisons and quantitative arms from public inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from evaluate import read_rgb, real_metrics
from PIL import Image
from scorecard import BENCHMARKS
from skimage.metrics import structural_similarity

from gyrorestore import real
from gyrorestore.initializer import network, predict, sha256
from gyrorestore.pipeline import Restorer
from gyrorestore.sharpen import apply, maps_from_poses

GDN_SHA256 = "2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283"
PAPER_CASES = {"synthetic": ("000470", "000596", "000117", "000505"), "real": ("090", "088", "027")}


def official_model(path, device="mps"):
    if sha256(path) != GDN_SHA256:
        raise ValueError("Expected the published GyroBlur-Synth checkpoint")
    model = network()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def linear_tensor(rgb):
    return torch.from_numpy(rgb.copy()).to("mps").permute(2, 0, 1).float() / 255


def bytes_rgb(tensor):
    return (tensor.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()


def display(rgb):
    return np.rint(255 * (rgb / 255) ** (1 / 2.2)).astype("uint8")


def texture_crop(observation):
    """Select the native (left, top, width, height) crop using displayed observation gradients."""
    h, w = observation.shape[:2]
    dy, dx = np.gradient(observation.astype(float).mean(-1))
    strength = np.minimum(np.hypot(dx, dy), 24)
    n = 192
    _, top, left = max(
        (strength[t : t + n, col : col + n].mean(), t, col)
        for t in range(64, h - n - 63, 48)
        for col in range(64, w - n - 63, 48)
    )
    return left, top + 24, n, 144


def crop_strip(images):
    left, top, width, height = texture_crop(images[0])
    strip = Image.new("RGB", (width * len(images) + 4 * (len(images) - 1), height), "white")
    for j, rgb in enumerate(images):
        tile = Image.fromarray(rgb[top : top + height, left : left + width])
        strip.paste(tile, (j * (width + 4), 0))
    return strip


def synth_arms(data, case, hybrid, gdn):
    obs = read_rgb(data / "avg_blur" / (case + ".png"))
    ref = read_rgb(data / "sharp" / (case + ".png"))
    field = np.load(data / "camera_motion_field" / (case + ".npy"))
    cmf = torch.from_numpy(field).permute(2, 0, 1).float().to("mps")
    values = {
        "gdn": bytes_rgb(predict(gdn, linear_tensor(obs), cmf)),
        "hybrid": hybrid.synthetic(obs, field, before_trees=True),
        "selected": hybrid.synthetic(obs, field),
    }
    return obs, ref, values


def real_arms(data, case, hybrid, gdn):
    obs = read_rgb(data / (case + ".png"))
    meta = json.loads((data / (case + ".json")).read_text())
    h, w, _ = real.geometry(meta)
    maps = maps_from_poses(h.numpy(), w.numpy(), obs.shape[:2])
    g = predict(gdn, linear_tensor(obs), real.b6_field(meta, "mps")).clamp(0, 1)
    g = bytes_rgb(g.cpu().pow(1 / 2.2))
    base = hybrid.real(obs, meta, before_finish=True)
    observed = torch.from_numpy(obs.copy()).permute(2, 0, 1).float() / 255
    return bytes_rgb(observed.pow(1 / 2.2)), {
        "gdn": g,
        "gdn_filtered": apply(g, maps),
        "hybrid": base,
        "selected": apply(base, maps),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PAPER_CASES)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="new directory for scores.csv and paper crops")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gdn", type=Path, required=True)
    parser.add_argument("--metric-weights", type=Path, default=Path(torch.hub.get_dir()))
    parser.add_argument("--cases", nargs="+", help="explicit zero-padded IDs for a smoke run")
    parser.add_argument(
        "--save-real-bases",
        action="store_true",
        help="also save each scene's unsharpened display-pixel gdn.png and hybrid.png for blind comparison",
    )
    args = parser.parse_args()
    if args.save_real_bases and args.profile != "real":
        parser.error("--save-real-bases requires the real profile")
    torch.set_num_threads(3)
    hybrid, gdn = Restorer(args.checkpoint), official_model(args.gdn)
    synthetic = args.profile == "synthetic"
    groups = {}
    if synthetic:
        cases = [f"{i:06}" for i in range(1, 641)]
    else:
        with (BENCHMARKS / "gyroblur-real.csv").open() as file:
            groups = {r["scene"]: r["split"] for r in csv.DictReader(file)}
        cases = sorted(groups)
        measure = real_metrics(args.metric_weights)
    chosen = args.cases or cases
    if set(chosen) - set(cases) or len(chosen) != len(set(chosen)):
        parser.error("unknown or duplicate case ID")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "scores.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["frame", "method", "psnr", "ssim"]
            if synthetic
            else ["scene", "split", "method", "topiq", "niqe"]
        )
        for case in chosen:
            if synthetic:
                obs, ref, arms = synth_arms(args.data, case, hybrid, gdn)
                for method, img in arms.items():
                    err = (img.astype(float) - ref) / 255
                    writer.writerow(
                        [
                            case,
                            method,
                            -10 * np.log10(np.mean(err**2)),
                            structural_similarity(img, ref, channel_axis=2, data_range=255),
                        ]
                    )
                if case in PAPER_CASES[args.profile]:
                    crop_strip(
                        [display(im) for im in (obs, arms["gdn"], arms["selected"], ref)]
                    ).save(args.output / f"synth-{case}.png")
            else:
                obs, arms = real_arms(args.data, case, hybrid, gdn)
                if args.save_real_bases:
                    folder = args.output / case
                    folder.mkdir()
                    for name in ("gdn", "hybrid"):
                        Image.fromarray(arms[name]).save(folder / f"{name}.png")
                for method, img in {"observed": obs, **arms}.items():
                    writer.writerow([case, groups[case], method, *measure(img)])
                if case in PAPER_CASES[args.profile]:
                    crop_strip([obs, *arms.values()]).save(args.output / f"real-{case}.png")
            file.flush()


if __name__ == "__main__":
    main()
