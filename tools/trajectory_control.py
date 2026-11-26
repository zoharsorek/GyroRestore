"""Frozen trajectory intervention on every official GyroBlur-Synth test frame."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from evaluate import read_rgb

from gyrorestore import poses
from gyrorestore.exposure import smooth, verified_points
from gyrorestore.initializer import predict, sha256
from gyrorestore.pipeline import Restorer

ROOT = Path(__file__).resolve().parents[1]
COUNT = 640
ARMS = (
    "initializer",
    "image",
    "pre_tree",
    "hybrid_image",
    "measured",
    "donor",
    "donor_equal_length",
    "scale_0",
    "scale_half",
    "scale_one_half",
)


def path_length(h):
    xs, ys = np.meshgrid(np.linspace(0, 1279, 17), np.linspace(0, 719, 11))
    grid = np.stack((xs.ravel(), ys.ravel(), np.ones(xs.size)))
    path = h @ grid
    coords = path[:, :2] / path[:, 2:]
    return float(np.linalg.norm(np.diff(coords, axis=0), axis=1).sum(axis=0).mean())


def prepare(data, out):
    """Derive geometry and assign donors from measured fields, before loading any target."""
    if (out / "rows").exists():
        raise FileExistsError("Choose a fresh directory when rebuilding trajectory assignments.")
    blocks = json.loads((ROOT / "reproduction/records/s77-e1-prep/blocks.json").read_text())[
        "blocks"
    ]
    geoms, sizes = [], []
    for i in range(1, COUNT + 1):
        field = np.load(data / "camera_motion_field" / f"{i:06}.npy")
        nine = np.linalg.inv(verified_points(field))
        h = poses.retime(poses.corrected(np.repeat(nine, 10, axis=0)[:81])[0]).astype("f")
        sizes.append(path_length(h))
        geoms.append(h)
    rows = []
    for i, size in enumerate(sizes):
        group = blocks[str(i + 1)]
        j = min(
            (j for j in range(COUNT) if blocks[str(j + 1)] != group),
            key=lambda j: (abs(np.log(sizes[j] / size)), j),
        )
        rows.append(
            dict(
                frame=i + 1,
                block=group,
                length=size,
                donor=j + 1,
                donor_block=blocks[str(j + 1)],
                donor_length=sizes[j],
            )
        )
    np.save(out / "poses.npy", np.stack(geoms))
    with (out / "donors.csv").open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Prepared", len(rows), flush=True)


def image_features(y, initial):
    low = smooth(initial, 2)
    channels = [low, y.new_ones((1, *y.shape[1:]))]
    channels.extend(smooth(v, s) for v in (y - initial, initial - low) for s in (2, 5))
    a = torch.cat(channels)
    return torch.cat([a, a * low.mean(0)]).contiguous()


def control_readout(shader, arrays, features, anchor):
    h, w = anchor.shape[-2:]
    delta = torch.empty_like(anchor, memory_format=torch.contiguous_format)
    shader.forest(
        features,
        *arrays,
        delta,
        torch.tensor(h * w, device="mps", dtype=torch.int32),
        threads=3 * h * w,
    )
    return (anchor + delta.clamp(-0.05, 0.05)).clamp(0, 1)


def pixels(x):
    return (x * 255).byte().permute(1, 2, 0).cpu().numpy()


def scaled_geometry(h, scale):
    from scipy.spatial.transform import Rotation

    angular = Rotation.from_matrix(poses.Kinv @ h.astype(float) @ poses.K).as_rotvec()
    scaled = Rotation.from_rotvec(angular * scale).as_matrix()
    return (poses.K @ scaled @ poses.Kinv).astype("f")


def normalize_length(reference, donor):
    from scipy.optimize import brentq

    size = path_length(reference)
    scale = brentq(lambda a: path_length(scaled_geometry(donor, a)) - size, 0, 3, xtol=1e-7)
    geometry = scaled_geometry(donor, scale)
    if abs(path_length(geometry) / size - 1) > 1e-5:
        raise ValueError("Donor trajectory length failed to match")
    return geometry


def render_arms(model, trees, data, geoms, i, j, official, crop_dir, boxes, supplemental_only):
    stem = f"{i:06}"
    img = read_rgb(data / "avg_blur" / (stem + ".png"))
    field = np.load(data / "camera_motion_field" / (stem + ".npy"))
    field = torch.from_numpy(field).permute(2, 0, 1).contiguous().float().to("mps")
    y = torch.from_numpy(img.copy()).to("mps").permute(2, 0, 1).float() / 255
    if official is not None and not (crop_dir / (stem + ".npy")).is_file():
        top, left = boxes[str(i)]
        whole = predict(official, y, field)
        central = whole[:, top + 96 : top + 288, left + 96 : left + 288].contiguous().cpu().numpy()
        crop_path = crop_dir / (stem + ".npy")
        with crop_path.with_suffix(".tmp").open("wb") as fp:
            np.save(fp, central)
        crop_path.with_suffix(".tmp").replace(crop_path)
        del whole
    init = predict(model.net, y, field).clamp(0, 1)
    equal_geometry = normalize_length(geoms[i - 1], geoms[j - 1])
    equal_base = model._correct_initial(y, init, img, equal_geometry)
    equal_result = pixels(model._tree_finish(y, init, equal_base, equal_geometry))
    if supplemental_only:
        return {"donor_equal_length": equal_result}
    a = image_features(y, init)
    shader = model.forest[0]
    base = model._correct_initial(y, init, img, geoms[i - 1])
    measured = model._tree_finish(y, init, base, geoms[i - 1])
    wrong = model._correct_initial(y, init, img, geoms[j - 1])
    wrong = model._tree_finish(y, init, wrong, geoms[j - 1])
    result = {
        "initializer": pixels(init),
        "image": pixels(control_readout(shader, trees["image"], a, init)),
        "pre_tree": pixels(base),
        "hybrid_image": pixels(control_readout(shader, trees["hybrid_image"], a, base)),
        "measured": pixels(measured),
        "donor": pixels(wrong),
        "donor_equal_length": equal_result,
    }
    for label, scale in [("scale_0", 0), ("scale_half", 0.5), ("scale_one_half", 1.5)]:
        geometry = scaled_geometry(geoms[i - 1], scale)
        shifted = model._correct_initial(y, init, img, geometry)
        result[label] = pixels(model._tree_finish(y, init, shifted, geometry))
    return result


def score_case(i, data, images):
    import cv2

    # Exact integer window sums and sample-covariance normalization give the same
    # 7x7 uniform-window RGB SSIM as the benchmark's skimage implementation.
    ref = read_rgb(data / "sharp" / f"{i:06}.png").astype(np.float64)

    def box(a):
        return cv2.boxFilter(a, -1, (7, 7))[3:-3, 3:-3]

    mx = box(ref)
    vx = (box(ref * ref) - mx * mx) * 49 / 48
    out = {}
    for name, img in images.items():
        z = img.astype(np.float64)
        mse = np.mean((ref - z) ** 2)
        my = box(z)
        vy = (box(z * z) - my * my) * 49 / 48
        cxy = (box(z * ref) - mx * my) * 49 / 48
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        ratio = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        out[name] = [float(10 * np.log10(255**2 / mse)), float(ratio.mean())]
    return out


@torch.inference_mode()
def run(args):
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    cv2.setNumThreads(1)
    models = Restorer(args.checkpoint)
    boxes = json.loads((ROOT / "reproduction/records/s77-e1-prep/crops.json").read_text())["boxes"]
    official = None
    if args.gdn is not None:
        from paper_results import official_model

        official = official_model(args.gdn)
        args.e1_crops.mkdir(exist_ok=True, parents=True)
    digests = {
        name: digest
        for digest, name in (
            line.split()
            for line in (ROOT / "reproduction/trajectory-models.sha256").read_text().splitlines()
        )
    }
    trees = {}
    for arm in ("image", "hybrid_image"):
        path = args.controls / f"{arm}.npz"
        if sha256(path) != digests[path.name]:
            raise ValueError(f"unexpected model {path}")
        with np.load(path) as state:
            trees[arm] = [
                torch.from_numpy(state[k]).to("mps") for k in ("nodes", "values", "roots")
            ]
    geom = np.load(args.out / "poses.npy")
    with (args.out / "donors.csv").open() as f:
        donors = {int(row["frame"]): int(row["donor"]) for row in csv.DictReader(f)}
    if set(donors) != set(range(1, COUNT + 1)) or geom.shape != (COUNT, 81, 3, 3):
        raise ValueError("Incomplete donor manifest or trajectory cache")
    directory = args.out / "rows"
    directory.mkdir(exist_ok=True)

    def save(i, future):
        path = directory / f"{i:06}.json"
        tmp = path.with_suffix(".tmp")
        scores = json.loads(path.read_text()) if path.exists() else {}
        scores.update(future.result())
        if set(scores) != set(ARMS):
            raise ValueError(f"Incomplete scores for {i}")
        tmp.write_text(json.dumps(scores) + "\n")
        tmp.replace(path)
        if i % 20 == 0:
            print(f"Scored {i}/{COUNT}", flush=True)

    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = None
        for i, j in donors.items():
            path = directory / f"{i:06}.json"
            supplemental_only = False
            if path.exists():
                done = set(json.loads(path.read_text()))
                if done == set(ARMS):
                    continue
                if done != set(ARMS) - {"donor_equal_length"}:
                    raise ValueError(f"Incomplete result {path}")
                supplemental_only = True
            outputs = render_arms(
                models,
                trees,
                args.data,
                geom,
                i,
                j,
                official,
                args.e1_crops,
                boxes,
                supplemental_only,
            )
            if pending:
                save(*pending)
            pending = (i, worker.submit(score_case, i, args.data, outputs))
        if pending:
            save(*pending)
    with (args.out / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("frame", "method", "psnr", "ssim"))
        for i in sorted(donors):
            row = json.loads((directory / f"{i:06}.json").read_text())
            writer.writerows((f"{i:06}", arm, *row[arm]) for arm in ARMS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--gdn", type=Path)
    parser.add_argument("--e1-crops", type=Path)
    args = parser.parse_args()
    if (args.gdn is None) != (args.e1_crops is None):
        parser.error("supply --gdn and --e1-crops together")
    if args.mode == "run" and (args.controls is None or args.checkpoint is None):
        parser.error("run requires --checkpoint and --controls")
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode == "prepare":
        prepare(args.data, args.out)
    else:
        run(args)


if __name__ == "__main__":
    main()
