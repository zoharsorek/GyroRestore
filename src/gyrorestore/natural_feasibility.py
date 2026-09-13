"""Protocol012: fixed natural-image diagnosis with independent observation rendering."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates

from gyrorestore.drunet import GRAY_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.input_audit import LUMA, K, read_gyro
from gyrorestore.intake import sha256
from gyrorestore.ircnn import load_stages
from gyrorestore.motion_field import generate
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import restore_pnp, schedule
from gyrorestore.spatial_profile import regions


def render(sharp, poses, weights):
    """Independent SciPy bilinear integration; poses map observed pixels into sharp pixels."""
    height, width = sharp.shape
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x, y, np.ones_like(x))).reshape(3, -1)
    result = np.zeros(height * width, np.float64)
    for pose, weight in zip(poses, weights, strict=True):
        q = pose @ pixels
        front = q[2] > 1e-8
        denominator = np.where(front, q[2], 1)
        result += (
            weight
            * front
            * map_coordinates(
                np.asarray(sharp, np.float64),
                [q[1] / denominator, q[0] / denominator],
                order=1,
                mode="grid-constant",
                prefilter=False,
            )
        )
    return result.reshape(height, width)


def prepare_case(sample, times, rates):
    """Construct all fixed hypotheses and shared support before any restoration scores."""
    entry = sample["assets"]["sharp"]
    if sha256(entry["path"]) != entry["sha256"]:
        raise ValueError("sharp-image checksum mismatch")
    sharp = np.array(Image.open(entry["path"]).convert("RGB"), np.float32) / 255 @ LUMA
    start = sample["start_index"]
    if start < 0 or start + 11 > len(times):
        raise ValueError("invalid gyro slice")
    query = times[start : start + 11]
    if query[-1] + 5_000_000 > times[-1]:
        raise ValueError("shifted gyro window needs observed coverage")
    noise = np.random.default_rng(230000 + int(sample["id"])).normal(size=(11, 3))
    operators = {}
    for name, gyro_std, offset_ns in [
        ("matched", 0, 0),
        ("gyro_005", 0.005, 0),
        ("gyro_020", 0.02, 0),
        ("time_1ms", 0, 1_000_000),
        ("time_5ms", 0, 5_000_000),
    ]:
        shifted = (
            np.stack(
                [
                    np.interp(query + offset_ns - times[0], times - times[0], rates[:, axis])
                    for axis in range(3)
                ],
                -1,
            )
            + gyro_std * noise
        )
        field = generate(query, shifted, K, sharp.shape)
        operators[name] = field.operator()
    mask = torch.stack([op.mask for op in operators.values()]).all(0)
    matched = operators["matched"]
    # Preserve the exact double-precision representation of the supplied float32 geometry.
    clean = render(sharp, matched.homographies.double().numpy(), matched.weights.double().numpy())
    observed = (
        clean + np.random.default_rng(160000 + int(sample["id"])).normal(0, 0.01, sharp.shape)
    ).astype(np.float32)
    return sharp, observed, operators, mask


def gate(rows, groups):
    """A baseline must meet both fixed quality improvements and convergence in both groups."""
    accepted = []
    for method in ("ircnn_fixed", "ircnn_shared", "dpir"):
        passed = True
        for group in sorted(set(groups.values())):
            subset = [r for r in rows if r["method"] == method and groups[r["id"]] == group]
            passed &= bool(subset) and all(r["failure"] is None for r in subset)
            passed &= bool(subset) and np.mean([r["delta_psnr_db"] for r in subset]) >= 1
            passed &= bool(subset) and np.mean([r["delta_ssim"] for r in subset]) >= 0
        if passed:
            accepted.append(method)
    return accepted


def run(selection, gyro_path, ircnn_checkpoint, dpir_checkpoint, output, *, device="mps"):
    """Run the matched gate first; retain failures and stop the mismatch grid if it fails."""
    spec = json.loads(Path(selection).read_text())
    if sha256(gyro_path) != spec["gyro_sha256"]:
        raise ValueError("training gyro checksum mismatch")
    times, rates = read_gyro(gyro_path)
    torch.set_num_threads(1)
    prepared = {s["id"]: prepare_case(s, times, rates) for s in spec["samples"]}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = PenaltyHQS(
        load_stages(ircnn_checkpoint, schedule(0.01, 8)[1], device=device), cg_steps=300
    ).to(device)
    drunet = load_drunet(dpir_checkpoint, expected_sha256=GRAY_CHECKPOINT_SHA256, device=device)
    rows, accepted = [], []
    for condition in ("matched", "gyro_005", "gyro_020", "time_1ms", "time_5ms"):
        if condition != "matched" and not accepted:
            break
        for identity, (sharp, observed, operators, mask) in prepared.items():
            base = operators[condition]
            op = MotionBlur(
                base.homographies.to(device),
                base.weights.to(device),
                base.shape,
                mask=mask.to(device),
            )
            y = torch.from_numpy(observed)[None].to(device)
            input_score = regions(observed, sharp, mask.numpy())["full"]
            forward_rmse = float(
                (
                    (
                        op.forward(torch.from_numpy(sharp)[None].to(device))[0].cpu().numpy()
                        - observed
                    )[mask.numpy()]
                    ** 2
                ).mean()
                ** 0.5
            )
            for method, multiplier in (("ircnn_fixed", 1), ("ircnn_shared", 4), ("dpir", None)):
                started, failure, solves = perf_counter(), None, []
                try:
                    with torch.no_grad():
                        if method == "dpir":
                            result = restore_pnp(
                                y,
                                op.forward,
                                op.adjoint,
                                lambda x, s: denoise(drunet, x, s),
                                noise_sigma=0.01,
                                stages=8,
                                cg_steps=300,
                                mask=op.mask[None],
                            )
                            solves = [
                                {k: v for k, v in vars(s).items() if k != "image"}
                                for s in result.solves
                            ]
                            if not all(s.converged for s in result.solves):
                                raise RuntimeError("unconverged DPIR data solve")
                            prediction = result.image
                        else:
                            prediction, solves = model(
                                y, op, multiplier=multiplier, diagnostics=True
                            )
                        prediction = prediction.cpu().numpy()[0]
                except (RuntimeError, ValueError) as error:
                    prediction, failure = observed, str(error)
                seconds = perf_counter() - started
                scores = regions(prediction, sharp, mask.numpy())
                row = {
                    "id": identity,
                    "condition": condition,
                    "method": method,
                    "failure": failure,
                    "seconds": seconds,
                    "solves": solves,
                    "scores": scores,
                    "input": input_score,
                    "delta_psnr_db": scores["full"]["psnr_db"] - input_score["psnr_db"],
                    "delta_ssim": scores["full"]["ssim"] - input_score["ssim"],
                    "forward_rmse": forward_rmse,
                }
                rows.append(row)
                (output / f"{identity}-{condition}-{method}.json").write_text(
                    json.dumps(row, indent=2) + "\n"
                )
                print(
                    json.dumps(
                        {
                            "id": identity,
                            "condition": condition,
                            "method": method,
                            "failure": failure,
                            "delta_psnr_db": row["delta_psnr_db"],
                        }
                    ),
                    flush=True,
                )
        if condition == "matched":
            accepted = gate(rows, spec["groups"])
    report = {
        "scope": "Protocol012 feasibility, no independent validation claim",
        "device": device,
        "selection_sha256": sha256(selection),
        "accepted_baselines": accepted,
        "mismatch_grid_executed": bool(accepted),
        "rows": rows,
        "source_hashes": {
            name: sha256(Path(__file__).with_name(name))
            for name in [
                "natural_feasibility.py",
                "operator.py",
                "motion_field.py",
                "penalty.py",
                "pnp.py",
                "spatial_profile.py",
            ]
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
