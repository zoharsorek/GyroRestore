"""Protocol010: provenance-bound forward-model diagnostics, never calibration fitting."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gyrorestore.cmf_operator import decode, uniform
from gyrorestore.intake import sha256
from gyrorestore.motion_field import MotionField, generate
from gyrorestore.operator import MotionBlur
from gyrorestore.spatial_profile import regions

K = np.array([[2139.03493, 0, 640], [0, 2133.82853, 360], [0, 0, 1]])
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def read_gyro(path):
    """Preserve integer nanoseconds; reject nonfinite rates and nonincreasing time."""
    rows = [line.split() for line in Path(path).read_text().splitlines()]
    if not rows or any(len(row) != 4 for row in rows):
        raise ValueError("require timestamp and three angular velocities")
    times = np.array([int(row[0]) for row in rows], dtype=np.int64)
    rates = np.array([[float(v) for v in row[1:]] for row in rows])
    if not np.isfinite(rates).all() or not (np.diff(times) > 0).all():
        raise ValueError("require finite rates and increasing timestamps")
    return times, rates


def forward_metrics(fields, sharp, observed):
    """Same likelihood support across all hypotheses; references used only for diagnosis."""
    operators = {name: field.operator() for name, field in fields.items()}
    mask = torch.stack([op.mask for op in operators.values()]).all(0)
    scores = {}
    for name, op in operators.items():
        common = MotionBlur(op.homographies, op.weights, op.shape, mask=mask)
        predicted = common.forward(torch.from_numpy(sharp)[None])[0].numpy()
        metric = regions(predicted, observed, mask.numpy())
        scores[name] = {"rmse": float(np.sqrt(metric["full"]["mse"])), "regions": metric}
    return scores, float(mask.float().mean())


def run(manifest, raw_gyro, starting_points, output):
    """Audit the frozen IDs with zero-based raw slices; retain geometric failures by ID."""
    path, output = Path(manifest), Path(output)
    spec = json.loads(path.read_text())
    samples = spec["samples"]
    ids = [r["id"] for r in samples]
    if len(ids) < 2 or ids != sorted(set(ids)):
        raise ValueError("require at least two distinct sorted IDs")
    times, rates = read_gyro(raw_gyro)
    starts = np.atleast_1d(np.loadtxt(starting_points, dtype=np.int64))
    indices = [int(value) - 1 for value in ids]
    if any(i < 0 or i >= len(starts) for i in indices):
        raise ValueError("image ID has no starting-index record")
    if any(starts[i] < 0 or starts[i] + 11 > len(times) for i in indices):
        raise ValueError("11-sample slice outside gyro sequence")

    def asset(record, kind):
        entry = record[kind]
        source = path.parent / entry["path"]
        if sha256(source) != entry["sha256"]:
            raise ValueError("audit asset checksum mismatch")
        return source

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    torch.set_num_threads(1)
    for ordinal, sample in enumerate(samples):
        next_sample = samples[(ordinal + 1) % len(samples)]
        # Asset corruption aborts rather than silently reducing the evaluated population.
        sources = {kind: asset(sample, kind) for kind in ("blur", "sharp", "field")}
        next_field = asset(next_sample, "field")
        start = int(starts[indices[ordinal]])
        row = {"id": sample["id"], "shuffled_id": next_sample["id"], "start_index": start}
        try:
            released, errors = decode(np.load(sources["field"], allow_pickle=False))
            shuffled, _ = decode(np.load(next_field, allow_pickle=False))
            sharp = np.array(Image.open(sources["sharp"]).convert("RGB"), np.float32) / 255 @ LUMA
            observed = np.array(Image.open(sources["blur"]).convert("RGB"), np.float32) / 255 @ LUMA
            if (
                sharp.shape != released.shape
                or observed.shape != sharp.shape
                or shuffled.shape != sharp.shape
            ):
                raise ValueError("image/field geometries differ")
            clean = generate(times[start : start + 11], rates[start : start + 11], K, sharp.shape)
            distance = np.linalg.norm((clean.vectors - released.vectors).reshape(-1, 8, 2), axis=-1)
            fields = {
                "released": released,
                "clean_assumed_index": clean,
                "uniform": MotionField(
                    released.vectors, uniform(released.point_homographies, sharp.shape), sharp.shape
                ),
                "identity": MotionField(
                    released.vectors, np.broadcast_to(np.eye(3), (9, 3, 3)), sharp.shape
                ),
                "shuffled": shuffled,
            }
            scores, support = forward_metrics(fields, sharp, observed)
            row.update(
                failure=None,
                exposure_seconds=float(times[start + 10] - times[start]) * 1e-9,
                max_reprojection_px=max(errors),
                mean_vector_difference_px=float(distance.mean()),
                max_vector_difference_px=float(distance.max()),
                support_fraction=support,
                forward=scores,
            )
        except ValueError as error:
            row["failure"] = str(error)
        rows.append(row)
        with (output / "cases.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps({"completed": len(rows), "failure": row["failure"]}), flush=True)
    report = {
        "scope": "available-case forward discrepancy, not kernel accuracy or deblurring quality",
        "index_convention": "zero-based assumption; no alternative alignment search",
        "intrinsics": K.tolist(),
        "rows": rows,
        "manifest_sha256": sha256(path),
        "gyro_sha256": sha256(raw_gyro),
        "starting_points_sha256": sha256(starting_points),
        "source_hashes": {
            name: sha256(Path(__file__).with_name(name))
            for name in [
                "input_audit.py",
                "motion_field.py",
                "cmf_operator.py",
                "operator.py",
                "spatial_profile.py",
            ]
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
