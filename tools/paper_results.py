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
from gyrorestore.pipeline import Restorer, load_restorer, synthetic_geometry
from gyrorestore.sharpen import apply, maps_from_poses

GDN_SHA256 = "2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283"
PAPER_CASES = {"synthetic": ("000470", "000117", "000505"), "real": ("090", "032", "100")}


def official_model(path, device="mps"):
    if sha256(path) != GDN_SHA256:
        raise ValueError("Expected the published GyroBlur-Synth checkpoint")
    model = network()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def linear_tensor(rgb, device="mps"):
    return torch.from_numpy(rgb.copy()).to(device).permute(2, 0, 1).float() / 255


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
    device = next(gdn.parameters()).device
    cmf = torch.from_numpy(field).permute(2, 0, 1).float().to(device)
    values = {
        "gdn": bytes_rgb(predict(gdn, linear_tensor(obs, device), cmf)),
        "hybrid": hybrid.synthetic(obs, field, before_trees=True),
        "selected": hybrid.synthetic(obs, field),
    }
    return obs, ref, values


def synthetic_agreement(args, model):
    """Replay the paper's paired PSNR/TOPIQ check on GDN and the 69-coefficient core."""
    import pyiqa

    topiq = pyiqa.create_metric(
        "topiq_nr",
        device="cpu",
        backbone_pretrain=False,
        pretrained_model_path=str(
            args.metric_weights / "checkpoints/cfanet_nr_koniq_res50-9a73138b.pth"
        ),
    )
    cases = [f"{i:06}" for i in range(1, 641)]
    chosen = args.cases or cases
    if set(chosen) - set(cases) or len(chosen) != len(set(chosen)):
        raise ValueError("Unknown or duplicate synthetic frame")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "scores.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "method", "psnr", "topiq"])
        for case in chosen:
            obs = read_rgb(args.data / "avg_blur" / (case + ".png"))
            target = read_rgb(args.data / "sharp" / (case + ".png"))
            field = np.load(args.data / "camera_motion_field" / (case + ".npy"))
            cmf = torch.from_numpy(field).permute(2, 0, 1).to("mps", torch.float32)
            _, initial, core = model._hybrid(obs, cmf, synthetic_geometry(field))
            for method, estimate in (("gdn", initial), ("hybrid", core)):
                linear = bytes_rgb(estimate)
                error = (linear.astype(float) - target) / 255
                display_rgb = (estimate.clamp(0, 1).pow(1 / 2.2) * 255).byte().cpu()
                quality = float(topiq(display_rgb[None].float() / 255))
                writer.writerow([case, method, -10 * np.log10(np.mean(error**2)), quality])
            stream.flush()


def real_arms(data, case, hybrid, gdn):
    obs = read_rgb(data / (case + ".png"))
    meta = json.loads((data / (case + ".json")).read_text())
    h, w, _ = real.geometry(meta)
    maps = maps_from_poses(h.numpy(), w.numpy(), obs.shape[:2])
    field = real.b6_field(meta, "mps")
    g = predict(gdn, linear_tensor(obs), field).clamp(0, 1)
    g = bytes_rgb(g.cpu().pow(1 / 2.2))
    geometry = h.float().numpy()
    y, initial, core = hybrid._hybrid(obs, field, geometry)
    trees = hybrid._tree_finish(y, initial, core, geometry)
    base = bytes_rgb(core.cpu().pow(1 / 2.2))
    observed = torch.from_numpy(obs.copy()).permute(2, 0, 1).float() / 255
    return bytes_rgb(observed.pow(1 / 2.2)), {
        "gdn": g,
        "gdn_filtered": apply(g, maps),
        "hybrid": base,
        "trees": bytes_rgb(trees.cpu().pow(1 / 2.2)),
        "selected": apply(base, maps),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=[*PAPER_CASES, "synthetic-agreement"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="new directory for scores.csv and paper crops")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--gdn", type=Path, help="official GDN weights for the synthetic and real comparisons"
    )
    parser.add_argument("--metric-weights", type=Path, default=Path(torch.hub.get_dir()))
    parser.add_argument("--cases", nargs="+", help="explicit zero-padded IDs for a smoke run")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.profile == "synthetic-agreement":
        synthetic_agreement(args, Restorer(args.checkpoint))
        return
    if args.gdn is None:
        parser.error("--gdn is required for the synthetic and real comparisons")
    hybrid = load_restorer(args.checkpoint, args.profile)
    gdn = official_model(args.gdn, device=next(hybrid.net.parameters()).device)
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
                        [
                            display(im)
                            for im in (obs, arms["gdn"], arms["hybrid"], arms["selected"], ref)
                        ]
                    ).save(args.output / f"synth-{case}.png")
            else:
                obs, arms = real_arms(args.data, case, hybrid, gdn)
                for method, img in {"observed": obs, **arms}.items():
                    writer.writerow([case, groups[case], method, *measure(img)])
                if case in PAPER_CASES[args.profile]:
                    order = ("gdn", "hybrid", "trees", "gdn_filtered", "selected")
                    crop_strip([obs, *(arms[method] for method in order)]).save(
                        args.output / f"real-{case}.png"
                    )
            file.flush()


if __name__ == "__main__":
    main()
