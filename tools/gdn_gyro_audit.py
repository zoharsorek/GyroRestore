"""Full-test shared-input interventions following GyroDeblurNet supplement Tables S2–S3."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate import read_rgb
from gyrovd import generate
from paper_results import bytes_rgb, display, linear_tensor, official_model, texture_crop
from PIL import Image
from trajectory_control import score_case

from gyrorestore import poses
from gyrorestore.initializer import predict
from gyrorestore.pipeline import Restorer, synthetic_geometry

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("clean", "noise20", "center1000")
METHODS = ("gdn", "core", "trees")
IDS = range(1, 641)
MEAN = np.array([-0.00005643153, -0.00006369004, 0.00021379517])
SD = np.array([0.0008631607, 0.0015023947, 0.0007655643])
SEED = 20261129
FIGURE_ID = 384


def shared_fields(times, rates, frame):
    for condition in CONDITIONS:
        k = poses.K.copy()
        sampled = rates
        if condition == "noise20":
            rng = np.random.default_rng([SEED, frame, 1])
            sampled = rates + rng.normal(MEAN, 20 * SD, size=rates.shape)
        if condition == "center1000":
            rng = np.random.default_rng([SEED, frame, 2])
            k[:2, 2] += rng.uniform(-1000, 1000, size=2)
        yield condition, generate(times, sampled, k, (720, 1280))


@torch.inference_mode()
def restore(image, field, gdn, model, coarse_control):
    y = linear_tensor(image)
    supplied = torch.from_numpy(np.ascontiguousarray(field.transpose(2, 0, 1))).to("mps")
    initial = predict(gdn, y, supplied).clamp(0, 1)
    geometry = synthetic_geometry(field)
    core = model._correct_initial(y, initial, image, geometry)
    tree = model._tree_finish(y, initial, core, geometry)
    images = {"gdn": bytes_rgb(initial), "core": bytes_rgb(core), "trees": bytes_rgb(tree)}
    if coarse_control:
        coarse = geometry[::10].copy()
        base = model._correct_initial(y, initial, image, coarse)
        images["core9"] = bytes_rgb(base)
        images["trees9"] = bytes_rgb(model._tree_finish(y, initial, base, coarse))
    return images


def save_scores(frame, data, out, image, results):
    scores = score_case(frame, data, results)
    if not np.isfinite(list(scores.values())).all():
        raise ValueError(f"Nonfinite score in frame {frame}")
    if frame == FIGURE_ID:
        folder = out / "example"
        folder.mkdir(exist_ok=True)
        observed = display(image)
        x, y, w, h = texture_crop(observed)
        examples = {"observed": image, "sharp": read_rgb(data / "sharp" / f"{frame:06}.png")}
        for condition in CONDITIONS:
            for method in ("gdn", "trees"):
                examples[f"{condition}_{method}"] = results[f"{condition}/{method}"]
        for name, rgb in examples.items():
            Image.fromarray(display(rgb[y : y + h, x : x + w])).save(folder / f"{name}.png")
        (folder / "crop.json").write_text(json.dumps(dict(frame=frame, xywh=[x, y, w, h])) + "\n")
    path = out / "rows" / f"{frame:06}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(scores, allow_nan=False) + "\n")
    temporary.replace(path)


def aggregate(out):
    panels = {}
    with (out / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["frame", "condition", "method", "psnr", "ssim"])
        for frame in IDS:
            scores = json.loads((out / "rows" / f"{frame:06}.json").read_text())
            for condition in CONDITIONS:
                methods = (*METHODS, "core9", "trees9") if condition == "clean" else METHODS
                for method in methods:
                    values = scores[f"{condition}/{method}"]
                    writer.writerow([frame, condition, method, *values])
                    panels.setdefault((condition, method), []).append(values)
    blocks = json.loads((ROOT / "reproduction/records/s77-e1-prep/blocks.json").read_text())[
        "blocks"
    ]
    tags = np.array([blocks[str(i)] for i in IDS])
    groups, counts = np.unique(tags, return_counts=True)
    draws = np.random.default_rng(0).integers(len(groups), size=(10000, len(groups)))
    sizes = counts[draws].sum(1)[:, None]
    report = {"frames": len(IDS), "groups": len(groups), "seed": SEED, "conditions": {}}
    for condition in CONDITIONS:
        arms = {}
        for (label, method), rows in panels.items():
            if label != condition:
                continue
            values = np.array(rows)
            result = {"mean": values.mean(0).tolist()}
            baselines = ["gdn"] if method != "gdn" else []
            if condition == "clean" and method in ("core", "trees"):
                baselines.append(f"{method}9")
            for baseline in baselines:
                delta = values - panels[(label, baseline)]
                sums = np.stack([delta[tags == group].sum(0) for group in groups])
                boot = sums[draws].sum(1) / sizes
                result[f"vs_{baseline}"] = {
                    "mean": delta.mean(0).tolist(),
                    "interval": np.percentile(boot, [2.5, 97.5], axis=0).T.tolist(),
                    "wins": (delta > 0).sum(0).tolist(),
                }
            arms[method] = result
        report["conditions"][condition] = arms
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gdn", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    data = args.dataset / "test"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = Restorer(args.checkpoint)
    gdn = official_model(args.gdn)
    gyro = args.dataset / "gyro_test.txt"
    times = np.loadtxt(gyro, usecols=0, dtype=np.int64)
    rates = np.loadtxt(gyro, usecols=(1, 2, 3))
    starts = np.loadtxt(data / "GyroBlur-Synth_test_starting_point.txt", dtype=int)
    if len(starts) != len(IDS) or starts.min() < 0 or starts.max() + 11 > len(times):
        raise ValueError("Invalid official test window indices")
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    print("Starting 640 full-recipe frames, three shared fields, frozen models", flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for frame in IDS:
            if (args.out / "rows" / f"{frame:06}.json").exists():
                continue
            image = read_rgb(data / "avg_blur" / f"{frame:06}.png")
            window = slice(starts[frame - 1], starts[frame - 1] + 11)
            results = {}
            for condition, field in shared_fields(times[window], rates[window], frame):
                arms = restore(image, field, gdn, model, condition == "clean")
                results.update({f"{condition}/{key}": value for key, value in arms.items()})
            if pending is not None:
                pending.result()
            pending = pool.submit(save_scores, frame, data, args.out, image, results)
            if frame == 1 or frame % 32 == 0:
                print(f"Restored {frame}/640", flush=True)
        if pending is not None:
            pending.result()
    aggregate(args.out)
    print("Completed all 640 frames", flush=True)


if __name__ == "__main__":
    main()
