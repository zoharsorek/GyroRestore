"""Verify frozen training candidates without claiming unverified scene independence."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from gyrorestore.input_audit import read_gyro
from gyrorestore.intake import sha256


def inventory(manifest, root, starts_path, gyro_path, *, expected_size=(1280, 720)):
    """Retain incomplete candidates and flag exact image duplicates/overlapping gyro windows."""
    manifest, root = Path(manifest), Path(root)
    spec = json.loads(manifest.read_text())
    ids = spec["ids"]
    if not ids or ids != sorted(set(ids)) or ids != [s["id"] for s in spec["samples"]]:
        raise ValueError("require matching nonempty distinct sorted IDs")
    times, _ = read_gyro(gyro_path)
    starts = np.atleast_1d(np.loadtxt(starts_path, dtype=np.int64))
    rows = []
    for identity in ids:
        index = int(identity) - 1
        if (
            index < 0
            or index >= len(starts)
            or starts[index] < 0
            or starts[index] + 11 > len(times)
        ):
            raise ValueError("invalid training gyro slice")
        start = int(starts[index])
        row = {
            "id": identity,
            "start_index": start,
            "gyro_span_seconds": float(times[start + 10] - times[start]) * 1e-9,
            "assets": {},
            "missing": [],
            "errors": [],
        }
        for kind in ["sharp", "avg_blur", "sat_mask"]:
            path = root / kind / f"{identity}.png"
            if not path.exists():
                row["missing"].append(kind)
                continue
            try:
                with Image.open(path) as image:
                    if (
                        image.format != "PNG"
                        or image.size != expected_size
                        or (kind != "sat_mask" and image.mode != "RGB")
                    ):
                        raise ValueError("unexpected training image specification")
                    pixels = np.array(image)
                    mode = image.mode
                with Image.open(path) as image:
                    image.verify()
                row["assets"][kind] = {
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                    "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                    "size": list(expected_size),
                    "mode": mode,
                    "bytes": path.stat().st_size,
                }
            except (OSError, ValueError) as error:
                row["errors"].append({"kind": kind, "error": str(error)})
        row["complete"] = not row["missing"] and not row["errors"]
        rows.append(row)
    duplicates, overlaps = [], []
    for left, right in combinations(rows, 2):
        if (
            "sharp" in left["assets"]
            and "sharp" in right["assets"]
            and left["assets"]["sharp"]["pixel_sha256"] == right["assets"]["sharp"]["pixel_sha256"]
        ):
            duplicates.append([left["id"], right["id"]])
        if abs(left["start_index"] - right["start_index"]) <= 10:
            overlaps.append([left["id"], right["id"]])
    return {
        "scope": "training intake only; no train/validation assignments",
        "manifest_sha256": sha256(manifest),
        "gyro_sha256": sha256(gyro_path),
        "starting_points_sha256": sha256(starts_path),
        "starting_index_count": len(starts),
        "gyro_samples": len(times),
        "expected_cases": len(ids),
        "complete_cases": sum(row["complete"] for row in rows),
        "rows": rows,
        "exact_sharp_duplicates": duplicates,
        "overlapping_gyro_windows": overlaps,
        "scene_independence": "unverified; pixel hashes do not establish independent scenes",
        "index_convention": "zero-based assumption, not independently confirmed",
        "source_sha256": sha256(__file__),
    }
