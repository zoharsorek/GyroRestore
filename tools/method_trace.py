"""Export registered native linear-RGB intermediates for the frame 117 method figure."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from evaluate import read_rgb
from gyrovd_cuda import CudaRestorer
from paper_results import display, texture_crop
from scalar_control import components
from scalar_source import atomic_json, cuda_chw, source_input
from trajectory_control import pixels

from gyrorestore.exposure import sparse_sigma
from gyrorestore.initializer import sha256


@torch.inference_mode()
def extract(inputs, output, checkpoint, visuals):
    frame = 117
    name = f"{frame:06}"
    obs, field, geometry = source_input(inputs / "test", frame)
    left, top, width, height = texture_crop(display(obs))
    bounds = np.s_[top : top + height, left : left + width]
    y = cuda_chw(obs) / 255
    model = CudaRestorer(checkpoint)
    captured = {}

    def transpose(residual, mask, ctx):
        captured["clipped"] = residual
        captured["mask"] = mask
        return model.cuda_ops.transpose(residual, mask, ctx)

    model.update = partial(model.update, transpose_fn=transpose)
    x0, direction, base = components(model, y, obs, torch.from_numpy(field).cuda(), geometry)
    hx0, valid, (_, weights) = model.cuda_ops.render(x0, geometry)
    r = y - hx0
    mask = captured["mask"].cpu().numpy()
    sigma = max(0.005, sparse_sigma(obs.astype("f") / 255, mask))
    if not torch.equal(captured["clipped"], r.clamp(-2 * sigma, 2 * sigma)):
        raise ValueError("The saved observation residual does not reproduce the solver input")

    native = dict(y=y, x0=x0, hx0=hx0, r=r, s=direction, pre_tree=base)
    arrays = {k: t.permute(1, 2, 0)[bounds].contiguous().cpu().numpy() for k, t in native.items()}
    if any(
        a.shape != (height, width, 3) or a.dtype != np.float32 or not np.isfinite(a).all()
        for a in arrays.values()
    ):
        raise ValueError("Unexpected method trace shape, dtype or values")
    if not np.array_equal(arrays["r"], arrays["y"] - arrays["hx0"]):
        raise ValueError("The exported residual does not match its registered source arrays")

    replay = {}
    if visuals:
        for arm, tensor in (("initializer", x0), ("pre_tree", base)):
            previous = read_rgb(visuals / name / (arm + ".png")).astype(np.int16)
            diff = pixels(tensor).astype(np.int16) - previous
            replay[arm] = {
                "equal_fraction": float(np.mean(diff == 0)),
                "max_abs": int(abs(diff).max()),
            }
            if replay[arm]["max_abs"] > 1 or replay[arm]["equal_fraction"] < 0.9999:
                raise ValueError(f"Full-frame {arm} replay disagrees with the evaluation PNG")

    output.mkdir(parents=True, exist_ok=True)
    archive = output / ("frame-" + name + ".npz")
    tmp = archive.with_suffix(".partial")
    xywh = [int(i) for i in (left, top, width, height)]
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            **arrays,
            mask=mask[bounds],
            valid=valid.bool().cpu().numpy()[bounds],
            crop_xywh=np.array(xywh),
            frame_id=frame,
        )
    tmp.replace(archive)
    files = {
        "observation": inputs / "test/avg_blur" / (name + ".png"),
        "field_delta": inputs / "test/field_delta" / (name + ".npy"),
        "geometry": inputs / "test/geometry" / (name + ".npy"),
        "checkpoint": checkpoint,
        "readout": checkpoint.parent / "readout.npy",
        "trace_script": Path(__file__),
        "components_script": Path(__file__).with_name("scalar_control.py"),
        "cuda_kernels": Path(__file__).with_name("gyrovd_cuda.py"),
        "exposure_update": Path(__file__).resolve().parents[1] / "src/gyrorestore/exposure.py",
    }
    atomic_json(
        archive.with_suffix(".json"),
        {
            "dataset": "GyroBlur-Synth test",
            "frame": frame,
            "crop_xywh": xywh,
            "crop_selector": "paper_results.texture_crop(paper_results.display(observation))",
            "layout": "HWC, native linear RGB float32",
            "shape_full_hw": list(obs.shape[:2]),
            "pose_count": len(geometry),
            "exposure_weights": weights.cpu().tolist(),
            "sigma": sigma,
            "residual_clip": [-2 * sigma, 2 * sigma],
            "coverage_floor": 0.2,
            "r": "y - H x0, before clipping or masking",
            "s": "H^T(mask * clip(r)) / max(H^T(mask), 0.2)",
            "mask": "all-pose-valid, excluding observed channels >= 250 after 7x7 dilation",
            "valid": "all-pose rendering support",
            "mask_fraction_in_crop": float(mask[bounds].mean()),
            "source_gate": model.gate.tolist(),
            "rgb_readout": model.readout[:, :, 0, 0].cpu().tolist(),
            "full_frame_replay_uint8": replay,
            "sha256": {k: sha256(v) for k, v in files.items()},
            "trace_sha256": sha256(archive),
            "device": torch.cuda.get_device_name(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Prepared scalar experiment inputs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--visuals", type=Path, help="Check against full-frame source evaluation PNGs"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    extract(args.inputs, args.output, args.checkpoint, args.visuals)
