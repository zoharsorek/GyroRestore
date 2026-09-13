"""First-case full-image engineering profile; never a complete benchmark claim."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion
from skimage.metrics import structural_similarity

from gyrorestore.cmf_operator import decode, uniform
from gyrorestore.drunet import GRAY_CHECKPOINT_SHA256, denoise, load_drunet
from gyrorestore.intake import sha256
from gyrorestore.ircnn import CHECKPOINT_SHA256, load_stages
from gyrorestore.motion_field import MotionField
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import restore_pnp, schedule


def regions(prediction, reference, mask):
    """Fixed full/center/periphery scoring, with complete valid SSIM windows."""
    height, width = reference.shape
    center = np.zeros_like(mask)
    center[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = True
    _, ssim = structural_similarity(reference, prediction, data_range=1, win_size=7, full=True)
    results = {}
    for name, region in {
        "full": np.ones_like(mask),
        "center": center,
        "periphery": ~center,
    }.items():
        valid = region & mask
        interior = binary_erosion(valid, structure=np.ones((7, 7)))
        error = (prediction.astype(float) - reference)[valid]
        mse = float(np.mean(error**2)) if error.size else None
        results[name] = {
            "pixels": int(valid.sum()),
            "mse": mse,
            "psnr_db": None if mse is None or mse == 0 else float(-10 * np.log10(mse)),
            "ssim": float(ssim[interior].mean()) if interior.any() else None,
            "ssim_windows": int(interior.sum()),
        }
    return results


def run(
    manifest,
    ircnn_checkpoint,
    dpir_checkpoint,
    parameters,
    output,
    *,
    device="mps",
    cg_steps=100,
    include_shuffled=False,
):
    """Profile only the first frozen ID, at full extent and unchanged Protocol007 settings."""
    if not isinstance(cg_steps, int) or isinstance(cg_steps, bool) or cg_steps < 1:
        raise ValueError("require a positive integer CG budget")
    path, output = Path(manifest), Path(output)
    spec = json.loads(path.read_text())
    sample = spec["samples"][0]

    def asset(kind, record=sample):
        item = record[kind]
        source = path.parent / item["path"]
        if sha256(source) != item["sha256"]:
            raise ValueError("profile asset checksum mismatch")
        return source

    image = np.array(Image.open(asset("blur")).convert("RGB"), dtype=np.float32) / 255
    field, residuals = decode(np.load(asset("field"), allow_pickle=False))
    if image.shape[:2] != field.shape:
        raise ValueError("image and field geometry differ")
    zero = np.zeros_like(field.vectors)
    fields = {
        "spatial": field,
        "uniform": MotionField(zero, uniform(field.point_homographies, field.shape), field.shape),
        "identity": MotionField(zero, np.broadcast_to(np.eye(3), (9, 3, 3)), field.shape),
    }
    shuffled_id = None
    if include_shuffled:
        ids = [record["id"] for record in spec["samples"]]
        if len(ids) < 2 or ids != sorted(set(ids)):
            raise ValueError("shuffling requires at least two distinct sorted IDs")
        shuffled_id = ids[1]
        shuffled, _ = decode(np.load(asset("field", spec["samples"][1]), allow_pickle=False))
        if shuffled.shape != field.shape:
            raise ValueError("shuffled field geometry differs")
        fields["shuffled"] = shuffled
    ops = {key: value.operator() for key, value in fields.items()}
    mask = torch.stack([op.mask for op in ops.values()]).all(0)
    ops = {
        key: MotionBlur(
            op.homographies.to(device), op.weights.to(device), op.shape, mask=mask.to(device)
        )
        for key, op in ops.items()
    }
    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    observed = torch.from_numpy(image @ luma)[None].to(device)
    model = PenaltyHQS(
        load_stages(ircnn_checkpoint, schedule(0.01, 8)[1], device=device), cg_steps=cg_steps
    ).to(device)
    state = torch.load(parameters, weights_only=True, map_location="cpu")
    if state["checkpoint_sha256"] != CHECKPOINT_SHA256 or state["theta"].shape != (8,):
        raise ValueError("incompatible scalar checkpoint")
    with torch.no_grad():
        model.theta.copy_(state["theta"].to(device))
    drunet = load_drunet(dpir_checkpoint, expected_sha256=GRAY_CHECKPOINT_SHA256, device=device)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    controls = [
        ("ircnn_fixed_spatial", "spatial", 1),
        ("ircnn_fixed_uniform", "uniform", 1),
        ("ircnn_shared_spatial", "spatial", 4),
        ("ircnn_shared_uniform", "uniform", 4),
        ("ircnn_learned_spatial", "spatial", None),
        ("ircnn_learned_uniform", "uniform", None),
        ("ircnn_learned_identity", "identity", None),
        ("dpir_spatial", "spatial", None),
        ("dpir_uniform", "uniform", None),
    ]
    if include_shuffled:
        controls.append(("ircnn_learned_shuffled", "shuffled", None))
    np.save(output / "mask.npy", mask.numpy())
    for name, kind, multiplier in controls:
        started, failure, solves = perf_counter(), None, []
        op = ops[kind]
        before = dict(op.calls)
        with torch.no_grad():
            try:
                if name.startswith("dpir_"):
                    result = restore_pnp(
                        observed,
                        op.forward,
                        op.adjoint,
                        lambda x, s: denoise(drunet, x, s),
                        noise_sigma=0.01,
                        stages=8,
                        cg_steps=cg_steps,
                        mask=op.mask[None],
                    )
                    solves = [
                        {k: v for k, v in vars(s).items() if k != "image"} for s in result.solves
                    ]
                    if not all(s.converged for s in result.solves):
                        raise RuntimeError("DPIR data solve failed the fixed convergence gate")
                    prediction = result.image
                else:
                    prediction, solves = model(
                        observed, op, multiplier=multiplier, diagnostics=True
                    )
                prediction = prediction.cpu().numpy()[0]
            except RuntimeError as error:
                prediction, failure = observed.cpu().numpy()[0], str(error)
        elapsed = perf_counter() - started
        # Reference becomes available only after the inference step finishes.
        reference = (
            np.array(Image.open(asset("sharp")).convert("RGB"), dtype=np.float32) / 255 @ luma
        )
        row = {
            "id": sample["id"],
            "method": name,
            "failure": failure,
            "wall_seconds": elapsed,
            "solves": solves,
            "operator_calls": {key: op.calls[key] - before[key] for key in before},
            "masked": regions(prediction, reference, mask.numpy()),
            "full_support": regions(prediction, reference, np.ones(field.shape, dtype=bool)),
        }
        np.save(output / f"{name}.npy", prediction)
        (output / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        rows.append(row)
        print(json.dumps({"method": name, "seconds": elapsed, "failure": failure}), flush=True)
    report = {
        "scope": "first frozen case engineering profile; not a 640-image benchmark",
        "id": sample["id"],
        "shape": list(field.shape),
        "device": device,
        "cg_steps": cg_steps,
        "rtol": 1e-5,
        "manifest_sha256": sha256(path),
        "parameter_sha256": sha256(parameters),
        "max_cmf_reprojection_px": max(residuals),
        "mask_fraction": float(mask.float().mean()),
        "rows": rows,
        "shuffled_control": {"enabled": include_shuffled, "source_id": shuffled_id},
        "mask_sha256": sha256(output / "mask.npy"),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
