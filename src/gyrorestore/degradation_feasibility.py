"""Protocol013: independently rendered temporal, noise, clipping and moving-overlay tests."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from gyrorestore.input_audit import K, read_gyro
from gyrorestore.intake import sha256
from gyrorestore.ircnn import load_stages
from gyrorestore.natural_feasibility import prepare_case, render
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.spatial_profile import regions


def resample(point_poses, count, intrinsics):
    """Spherical interpolation defines a continuous path through the supplied rotations."""
    if count < 3 or count % 2 != 1:
        raise ValueError("require an odd pose count >=3")
    rotations = np.linalg.inv(intrinsics) @ point_poses @ intrinsics
    interpolator = Slerp(np.linspace(0, 1, len(rotations)), Rotation.from_matrix(rotations))
    return (
        intrinsics @ interpolator(np.linspace(0, 1, count)).as_matrix() @ np.linalg.inv(intrinsics)
    )


def overlay(sharp, displacement):
    """Translate the central rectangle over its original background; midpoint is unchanged."""
    height, width = sharp.shape
    if not isinstance(displacement, int) or abs(displacement) > width // 4:
        raise ValueError("overlay displacement outside the declared image support")
    y0, y1, x0, x1 = 2 * height // 5, 3 * height // 5, 2 * width // 5, 3 * width // 5
    result = sharp.copy()
    result[y0:y1, x0 + displacement : x1 + displacement] = sharp[y0:y1, x0:x1]
    return result


def observations(sharp, base, identity):
    """All camera hypotheses and degradation draws are fixed before restoration."""
    operators = {}
    points = np.linalg.inv(base.homographies.double().numpy())
    for count in (9, 33, 129):
        poses = resample(points, count, K)
        weights = torch.ones(count)
        weights[[0, -1]] = 0.5
        operators[count] = MotionBlur(
            torch.from_numpy(np.linalg.inv(poses)).float(), weights / weights.sum(), base.shape
        )
    operators[9] = base
    mask = torch.stack([op.mask for op in operators.values()]).all(0)
    rng = np.random.default_rng(160000 + int(identity))
    noise = rng.normal(0, 0.01, sharp.shape)
    extra = np.random.default_rng(330000 + int(identity)).normal(size=sharp.shape)

    def predicted(op):
        return render(sharp, op.homographies.double().numpy(), op.weights.double().numpy())

    clean, dense = predicted(base), predicted(operators[129])
    cases = [(f"temporal_{count}", count, dense + noise) for count in (9, 33, 129)]
    cases.append(("matched", 9, clean + noise))
    for coefficient in (0.0005, 0.002):
        cases.append(
            (
                f"signal_{coefficient}",
                9,
                clean + noise + np.sqrt(coefficient * np.maximum(clean, 0)) * extra,
            )
        )
    for gain in (2, 4):
        cases.append((f"saturation_{gain}", 9, np.minimum(gain * clean, 1) / gain + noise))
    for distance in (4, 16):
        moving = np.zeros_like(clean)
        for index, (pose, weight) in enumerate(
            zip(base.homographies.double().numpy(), base.weights.double().numpy(), strict=True)
        ):
            shift = int(np.rint(distance * (2 * index / (len(base.weights) - 1) - 1)))
            frame = overlay(sharp, shift)
            moving += render(frame, pose[None], np.array([weight]))
        cases.append((f"moving_{distance}", 9, moving + noise))
    return (
        operators,
        mask,
        [(name, count, image.astype(np.float32)) for name, count, image in cases],
    )


def run(selection, gyro_path, gate_path, checkpoint, output, *, device="mps"):
    """Canonical IRCNN only; the feasibility gate cannot be replaced by visual preference."""
    spec = json.loads(Path(selection).read_text())
    gate = json.loads(Path(gate_path).read_text())
    if not gate["accepted_baselines"] or gate["selection_sha256"] != sha256(selection):
        raise ValueError("matched feasibility gate not satisfied for this selection")
    if sha256(gyro_path) != spec["gyro_sha256"]:
        raise ValueError("training gyro checksum mismatch")
    times, rates = read_gyro(gyro_path)
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = PenaltyHQS(
        load_stages(checkpoint, schedule(0.01, 8)[1], device=device), cg_steps=300
    ).to(device)
    rows = []
    selected = [s for s in spec["samples"] if s["id"] in {"000001", "005238"}]
    if len(selected) != 2:
        raise ValueError("require the two fixed feasibility IDs")
    for sample in selected:
        sharp, _, prepared, _ = prepare_case(sample, times, rates)
        operators, mask, cases = observations(sharp, prepared["matched"], sample["id"])
        for name, count, observed in cases:
            base = operators[count]
            op = MotionBlur(
                base.homographies.to(device),
                base.weights.to(device),
                base.shape,
                mask=mask.to(device),
            )
            y = torch.from_numpy(observed)[None].to(device)
            started, failure, solves = perf_counter(), None, []
            try:
                with torch.no_grad():
                    prediction, solves = model(y, op, multiplier=1, diagnostics=True)
                prediction = prediction.cpu().numpy()[0]
            except (RuntimeError, ValueError) as error:
                failure, prediction = str(error), observed
            elapsed = perf_counter() - started
            forward = op.forward(torch.from_numpy(sharp)[None].to(device))[0].cpu().numpy()
            row = {
                "id": sample["id"],
                "condition": name,
                "poses": count,
                "failure": failure,
                "solves": solves,
                "seconds": elapsed,
                "scores": regions(prediction, sharp, mask.numpy()),
                "input": regions(observed, sharp, mask.numpy()),
                "forward_rmse": float(
                    np.sqrt(np.mean((forward[mask.numpy()] - observed[mask.numpy()]) ** 2))
                ),
            }
            rows.append(row)
            (output / f"{sample['id']}-{name}.json").write_text(json.dumps(row, indent=2) + "\n")
            print(
                json.dumps(
                    {"id": sample["id"], "condition": name, "seconds": elapsed, "failure": failure}
                ),
                flush=True,
            )
    report = {
        "scope": "Protocol013 two-case degradation feasibility, not independent validation",
        "selection_sha256": sha256(selection),
        "gate_sha256": sha256(gate_path),
        "device": device,
        "rows": rows,
        "source_hashes": {
            name: sha256(Path(__file__).with_name(name))
            for name in [
                "degradation_feasibility.py",
                "natural_feasibility.py",
                "operator.py",
                "penalty.py",
                "motion_field.py",
            ]
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
