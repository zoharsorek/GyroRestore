"""Compare prepared S22 images and gyro fields with the pinned authors' real-camera code."""

import argparse
import ast
import csv
import hashlib
import json
import os
import textwrap
from pathlib import Path

import cv2
import numpy as np
import rawpy
import torch
from evaluate import read_rgb

from gyrorestore import real
from gyrorestore.initializer import sha256

SOURCE_SHA256 = "d69dfeeae01c6c7a7caba17eb1d330d884fb6379020f402f5a8b5fad6ef765f3"


def upstream(path):
    if sha256(path) != SOURCE_SHA256:
        raise ValueError("Expected real_data/test.py from the upstream revision in the protocol")
    source = path.read_text()
    gy, gx = np.mgrid[0:4000:8, 0:3040:8]
    ns = dict(torch=torch, np=np, os=os, rawpy=rawpy, cv2=cv2, SAMPLING_RATE=0.005)
    ns["center_vectors"] = torch.from_numpy(np.stack((gx, gy, np.ones_like(gx)), -1).astype("f"))

    def load_on_cpu(code):
        code = code.replace(".cuda()", ".cpu()").replace("device='cuda'", "device='cpu'")
        exec(compile(code, str(path), "exec"), ns)

    needed = {
        "process_raw_blurry",
        "find_closest_timestamp",
        "compute_rotation_matrix_vectorized_version",
        "compute_homography",
    }
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in needed:
            body = ast.get_source_segment(source, node)
            if node.name == "process_raw_blurry":
                body += "\n    return blurry"  # Expose the upstream function's local result.
            load_on_cpu(body)

    start = source.index("        gyro_file = os.path.join(folder,")
    end = source.index("        deblurred = model(blur, cmf", start)
    lines = textwrap.dedent(source[start:end]).splitlines()
    # The field does not depend on opening the unpopulated working-directory PNG.
    field_body = "\n".join(line for line in lines if not line.startswith("blur = torch.unsqueeze"))
    load_on_cpu(
        "def field(folder):\n" + textwrap.indent(field_body, "    ") + "\n    return cmf[0]"
    )
    return ns["process_raw_blurry"], ns["field"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("prepared", type=Path)
    p.add_argument("upstream_script", type=Path)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    convert, field = upstream(args.upstream_script)
    cases = sorted(s for s in args.raw.glob("[0-9][0-9][0-9]") if s.is_dir())
    if {s.name for s in cases} != {f"{i:03}" for i in range(1, 101) if i != 83}:
        raise ValueError("Expected the complete public Galaxy S22 release (99 scenes)")
    with args.csv.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "scene",
                "sha256_rgb",
                "max_field_error_pixels",
                "poses",
                "exposure_ns",
                "gyro_window_ns",
            ]
        )
        for scene in cases:
            rgb = convert(scene)
            if not np.array_equal(rgb, read_rgb(args.prepared / f"{scene.name}.png")):
                raise ValueError(f"Different prepared RGB for {scene.name}")
            meta = json.loads((args.prepared / f"{scene.name}.json").read_text())
            err = (field(scene) - real.b6_field(meta, "cpu")).abs().max().item()
            _, _, count = real.geometry(meta)
            writer.writerow(
                [
                    scene.name,
                    hashlib.sha256(rgb.tobytes()).hexdigest(),
                    err,
                    count,
                    int(meta["image_info"][2]),
                    meta["times_ns"][-1] - meta["times_ns"][0],
                ]
            )
            if err > 0.001:
                raise ValueError(f"{scene.name} gyro field differs by {err} pixels")


if __name__ == "__main__":
    main()
