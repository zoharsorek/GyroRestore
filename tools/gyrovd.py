"""Reproduce the published GDN control on the GyroVD-Syn 100-frame comparison."""

import argparse
import ast
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from gyrorestore.initializer import VENDOR, network, predict, sha256, verified_source

V1_GAMMA = 2.2
V1_K = np.array([[1356.7, 0, 541.6], [0, 1356.7, 965.49], [0, 0, 1]])
V1_CAMERA_FROM_IMU = np.diag([1.0, -1.0, -1.0])


def generate(timestamps_ns, gyro_camera, intrinsics, shape):
    """Apply the original generator to exactly 11 samples (rad/s, integer ns).

    Intrinsics refer to the supplied image/crop. Only the starting-index placeholder,
    camera matrix and image grid are supplied by this adapter. Source files stay intact.
    """
    times, rates, k = np.asarray(timestamps_ns), np.asarray(gyro_camera), np.asarray(intrinsics)
    if (
        times.shape != (11,)
        or not np.issubdtype(times.dtype, np.integer)
        or not (times[1:] > times[:-1]).all()
        or rates.shape != (11, 3)
        or not np.isfinite(rates).all()
        or k.shape != (3, 3)
        or not np.isfinite(k).all()
        or abs(np.linalg.det(k)) < 1e-12
        or len(shape) != 2
        or any(not isinstance(n, (int, np.integer)) or n < 2 or n % 2 for n in shape)
    ):
        raise ValueError(
            "require 11 increasing integer timestamps, finite rates/K, even image shape"
        )
    source = verified_source("generate_camera_motion_field.py")
    source = source.replace("starting_point = ...", "starting_point = 0")
    definitions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    y, x = np.mgrid[0 : shape[0] : 2, 0 : shape[1] : 2]
    namespace = {
        "np": np,
        "os": os,
        "einsum": np.einsum,
        "timestamp": times - times[0],
        "ang_vel_x": rates[:, 0],
        "ang_vel_y": rates[:, 1],
        "ang_vel_z": rates[:, 2],
        "center_vectors": np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float64),
    }
    exec(
        compile(
            ast.Module(body=definitions, type_ignores=[]),
            str(VENDOR / "generate_camera_motion_field.py"),
            "exec",
        ),
        namespace,
    )

    def calibrated_homography(rotation):
        h = k @ rotation @ np.linalg.inv(k)

        return h

    namespace["compute_homography"] = calibrated_homography
    with TemporaryDirectory() as directory:
        folder = Path(directory) / "test/camera_motion_field"
        folder.mkdir(parents=True)
        namespace["generate_camera_motion_field"]("field", "test", directory)
        vectors = np.load(folder / "field.npy", allow_pickle=False)
    if not np.isfinite(vectors).all():
        raise ValueError("motion projects through the camera plane")
    return vectors


def read_gyrodvd_frame(video, index):
    """One GyroVD-Syn blurry/sharp pair (1-based index) in V1's camera conventions.

    Returns linear portrait RGB float32 images, gyro rates (IMU frame, rad/s) with
    times in seconds, and the exposure window [first start, last end] on the same clock.
    Integer nanoseconds are reduced by the first gyro timestamp before conversion.
    """
    video = Path(video)

    def frame(folder, suffix):
        paths = sorted(p for p in (video / folder).glob(f"{index:06d}_*_{suffix}.png"))
        if len(paths) != 1:
            raise ValueError(f"expected one {folder} frame {index:06d}")
        return paths[0]

    blur_path, sharp_path = frame("blur", "blur"), frame("gt", "gt")
    fields = blur_path.name.split("_")
    start_ns, end_ns = int(fields[1]), int(fields[3])
    rows = [line.split(",") for line in (video / "meta_info/gyro.csv").read_text().split()]
    if not rows or any(len(row) != 4 for row in rows):
        raise ValueError("gyro.csv rows must be wx, wy, wz, timestamp_ns")
    stamps = np.array([int(float(row[3])) for row in rows], dtype=np.int64)
    rates = np.array([[float(v) for v in row[:3]] for row in rows])
    if not np.isfinite(rates).all() or not (np.diff(stamps) > 0).all():
        raise ValueError("require finite rates and increasing timestamps")
    origin = int(stamps[0])

    def linear(path):
        image = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255
        return np.ascontiguousarray(np.rot90(image, k=-1)) ** V1_GAMMA

    return {
        "blur": linear(blur_path),
        "sharp": linear(sharp_path),
        "times": (stamps - origin) * 1e-9,
        "rates": rates,
        "start": (start_ns - origin) * 1e-9,
        "end": (end_ns - origin) * 1e-9,
        "name": blur_path.name,
    }


def gdn_field(data, shape):
    """11 samples at evenly spaced exposure times (integer ns), IMU -> camera frame."""
    query = np.linspace(data["start"], data["end"], 11)
    rates = np.stack([np.interp(query, data["times"], data["rates"][:, a]) for a in range(3)], 1)
    field = generate(
        np.round(query * 1e9).astype(np.int64), rates @ V1_CAMERA_FROM_IMU.T, V1_K, shape
    )
    return torch.from_numpy(field).permute(2, 0, 1).float().contiguous()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, help="GyroVD_Syn_train directory")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="Official gdn_synth_epoch300.pt"
    )
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="mps")
    args = parser.parse_args()
    if (
        sha256(args.checkpoint)
        != "2583f2069cd0c0b0e66268b0b7200180c14a32f930a41094160a7c01e8440283"
    ):
        raise ValueError("Expected official GDN checkpoint")
    model = network().eval().to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    manifest = Path(__file__).resolve().parents[1] / "benchmarks/gyrovd-syn.csv"
    with manifest.open() as file, args.output.open("x") as dest:
        writer = csv.writer(dest)
        writer.writerow(["frame", "psnr", "ssim"])
        for r in csv.DictReader(file):
            if r["method"] != "gdn":
                continue
            index = int(r["frame"].rsplit("/", 1)[-1])
            video = args.videos / r["video"]
            data = read_gyrodvd_frame(video, index)
            image = torch.from_numpy(data["blur"]).permute(2, 0, 1).contiguous().to(args.device)
            field = gdn_field(data, data["blur"].shape[:2]).to(args.device)
            result = predict(model, image, field).cpu().clamp(0, 1).pow(1 / 2.2)
            encoded = np.rint(result.permute(1, 2, 0).numpy() * 255) / 255
            reference = np.rint(data["sharp"] ** (1 / 2.2) * 255) / 255
            err = encoded.astype("d") - reference
            writer.writerow(
                [
                    r["frame"],
                    -10 * np.log10(np.mean(err**2)),
                    structural_similarity(encoded, reference, channel_axis=2, data_range=1),
                ]
            )
            dest.flush()


if __name__ == "__main__":
    main()
