"""Test metadata shutter boundaries under identical motion input to GDN and the hybrid."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate import read_rgb, real_metrics
from paper_results import bytes_rgb, linear_tensor, official_model
from scipy.ndimage import maximum_filter

from gyrorestore import real
from gyrorestore.exposure import render, sparse_sigma
from gyrorestore.initializer import predict
from gyrorestore.pipeline import Restorer
from gyrorestore.sharpen import apply, maps_from_poses

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("gdn", "hybrid", "gdn_filtered", "selected")


def shutter_window(meta, gyro_file):
    rows = [line.split() for line in gyro_file.read_text().splitlines() if line.strip()]
    stamp = int(meta["image_info"][0])
    offset = np.array([int(r[0]) - stamp for r in rows], dtype=np.int64)
    duration = int(meta["image_info"][2])
    grid = np.rint(np.linspace(0, duration, 11)).astype(np.int64)
    if grid[0] < offset[0] or grid[-1] > offset[-1] or any(np.diff(offset) <= 0):
        raise ValueError(f"Gyro samples must bracket the full shutter window for {gyro_file}")
    rates = np.array([r[1:4] for r in rows], dtype=float)
    aligned = np.stack([np.interp(grid, offset, axis) for axis in rates.T], axis=-1)
    return {**meta, "times_ns": (stamp + grid).tolist(), "raw_rates": aligned.tolist()}


@torch.inference_mode()
def outputs(image, meta, model, gdn, save_images):
    y = linear_tensor(image)
    h, w, _ = real.geometry(meta)
    geoms = h.float().numpy()
    init = predict(gdn, y, real.b6_field(meta, "mps")).clamp(0, 1)
    core = model._correct_initial(y, init, image, geoms)
    p0, valid, _ = render(init, geoms)
    pc, _, _ = render(core, geoms)
    sat = maximum_filter(image.max(-1) >= 250, size=7, mode="constant")
    valid = valid.bool() & ~torch.from_numpy(sat).to(y.device)
    sigma = max(0.005, sparse_sigma(image.astype("f") / 255, valid.cpu().numpy()))
    delta = 2 * sigma

    def huber(predicted):
        # Standard Huber in linear RGB. Each restoration sees exactly the same mask/scale.
        distance = (y - predicted).abs()
        inner = distance.clamp_max(delta)
        values = inner * (distance - 0.5 * inner)
        return float(values.mean(0)[valid].mean())

    loss = [huber(p0), huber(pc)]
    if not save_images:
        return loss, {}
    maps = maps_from_poses(h.numpy(), w.numpy(), image.shape[:2])
    g, b = (bytes_rgb(z.cpu().pow(1 / 2.2)) for z in (init, core))
    return loss, {"gdn": g, "hybrid": b, "gdn_filtered": apply(g, maps), "selected": apply(b, maps)}


def save_scores(case, out, arms, huber, measure):
    with torch.inference_mode():
        scores = {k: measure(v) for k, v in arms.items()}
    path = out / "rows" / f"{case}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"metrics": scores, "huber": huber}, allow_nan=False) + "\n")
    tmp.replace(path)


def summarize(cases, out):
    summary = {}
    by_scene = {i: json.loads((out / "rows" / f"{i}.json").read_text()) for i in cases}
    with (ROOT / "benchmarks/gyroblur-real.csv").open() as f:
        current = {
            (r["scene"], r["method"]): [float(r["topiq"]), float(r["niqe"])]
            for r in csv.DictReader(f)
        }
    with (out / "scores.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scene", "window", "method", "topiq", "niqe", "linear_huber"])
        for window in ("published", "metadata"):
            arms = {}
            for j, method in enumerate(ARMS):
                vals = []
                for case in cases:
                    row = by_scene[case]
                    v = current[(case, method)] if window == "published" else row["metrics"][method]
                    v = list(v)
                    if j < 2:
                        v.append(row["huber"][window][j])
                    w.writerow([case, window, method, *v] + ([""] if j >= 2 else []))
                    vals.append(v)
                arms[method] = np.array(vals)
            result = {"means": {k: v.mean(0).tolist() for k, v in arms.items()}}
            for method, label in (("gdn", "base"), ("gdn_filtered", "sharpened")):
                compare = "hybrid" if label == "base" else "selected"
                dif = arms[compare][:, :2] - arms[method][:, :2]
                improves = dif * [1, -1] > 0
                result[label] = {
                    "deltas_topiq_niqe": dif.mean(0).tolist(),
                    "wins_topiq_niqe_both": [*improves.sum(0).tolist(), int(improves.all(1).sum())],
                }
            g, b = (arms[name][:, 2] for name in ("gdn", "hybrid"))
            result["reblur"] = {
                "median_scene_percent_reduction": float(np.median(100 * (1 - b / g))),
                "scenes_reduced": int((b < g).sum()),
                "scenes_reduced_with_lower_topiq": int(
                    ((b < g) & (arms["hybrid"][:, 0] < arms["gdn"][:, 0])).sum()
                ),
            }
            summary[window] = result
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "prepared", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--gdn", type=Path, required=True)
    p.add_argument("--metric-weights", type=Path, default=Path(torch.hub.get_dir()))
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    model = Restorer(args.checkpoint)
    gdn = official_model(args.gdn)
    measure = real_metrics(args.metric_weights)
    cases = [f"{n:03}" for n in range(1, 101) if n != 83]
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(1) as pool:
        pending = None
        for i, case in enumerate(cases):
            if (args.out / "rows" / f"{case}.json").exists():
                continue
            img = read_rgb(args.prepared / (case + ".png"))
            meta = json.loads((args.prepared / (case + ".json")).read_text())
            shared = shutter_window(meta, args.raw / case / "gyro.txt")
            old_loss, _ = outputs(img, meta, model, gdn, False)
            loss, arms = outputs(img, shared, model, gdn, True)
            if pending is not None:
                pending.result()
            pending = pool.submit(
                save_scores,
                case,
                args.out,
                arms,
                {"published": old_loss, "metadata": loss},
                measure,
            )
            if (i + 1) % 20 == 0:
                print(f"Restored {i + 1}/99", flush=True)
        if pending is not None:
            pending.result()
    summarize(cases, args.out)
    print("All 99 shutter controls complete", flush=True)


if __name__ == "__main__":
    main()
