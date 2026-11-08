#!/usr/bin/env python3
"""§44 CPU/device preprocessing parity and batch-16 calibration timing; no cloud launch."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from s36_mps_feasibility import ROOT, digest
from s37_recipe_isolation import fresh_item, initialized_head, save_json, sidecar
from s41_component_ablation import load_samples
from s43_timing_control import timing_loss

from gyrorestore import hprime, kernel_set, perturb
from gyrorestore.training.datasets.frames import FramePatches


def relative_l2(value, reference):
    return float(
        (value.double() - reference.double()).norm() / reference.double().norm().clamp_min(1e-8)
    )


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def preprocessing_metrics(rebuilt, reference):
    ref, got = reference["inputs_h"], rebuilt["inputs_h"]
    return {
        "image_exact": torch.equal(ref[:3], got[:3]),
        "masks_exact": torch.equal(ref[7:], got[7:]),
        "residual_relative_l2": relative_l2(got[3:6], ref[3:6]),
        "length_relative_l2": relative_l2(got[6], ref[6]),
        "sigma_relative": float(
            (rebuilt["sigma_n"] - reference["sigma_n"]).abs() / reference["sigma_n"]
        ),
    }


def preprocessing_passes(parity):
    return (
        parity["image_exact"]
        and parity["masks_exact"]
        and parity["residual_relative_l2"] <= 1e-3
        and parity["length_relative_l2"] <= 1e-5
        and parity["sigma_relative"] <= 1e-3
    )


def batch_loss(head, batch, device):
    pred, _ = head.with_scale(*(batch[k].to(device) for k in ("inputs_h", "sigma_n", "gyro")))
    return pred, timing_loss(pred, batch["recipe"].to(device))


def gradients(head, batch, device):
    pred, loss = batch_loss(head, batch, device)
    params = tuple(head.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    vector = (
        torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).flatten()
                for p, g in zip(params, grads, strict=True)
            ]
        )
        .detach()
        .cpu()
    )
    if not torch.isfinite(vector).all() or not torch.isfinite(loss):
        raise ValueError("Nonfinite gradient/loss")
    return pred.detach().cpu(), vector


def prepare(path):
    source = ROOT / "benchmarks/s40-multi-corruption"
    samples = load_samples(source)
    item = samples["fit"][0]
    case = int(item["case"])
    old = json.loads((ROOT / "benchmarks/s37-recipe-isolation/manifest.json").read_text())[0]
    assert case == old["case"] == 4541
    rowpath = Path(old["path"])
    assert digest(rowpath) == old["sha256"]
    entry = json.loads((source / "manifest.json").read_text())[0]
    assert entry["case"] == case and entry["index"] == 0 and entry["split"] == "train"
    payload = {
        "item": item,
        "row": FramePatches.record_at(rowpath),
        "stream": hprime.stream(str(ROOT / "repo-data/GyroBlur-Synth")),
        "perturbation": entry["perturbation"],
        "head": initialized_head().state_dict(),
        "batch": {
            k: torch.stack([it[k] for it in samples["fit"]])
            for k in ("inputs_h", "sigma_n", "gyro", "recipe")
        },
        "provenance": {"source": str(source), "row_sha256": digest(rowpath)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    torch.save(payload, path)
    sidecar(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.prepare:
        prepare(args.payload)
        return
    if args.out is None:
        parser.error("--out required for smoke")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "complete": False,
        "device": args.device,
        "torch": torch.__version__,
        "payload_sha256": digest(args.payload),
        "script_sha256": digest(__file__),
    }
    try:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA explicitly requested but unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS explicitly requested but unavailable")
        if device.type == "cuda":
            report["gpu"] = torch.cuda.get_device_name(0)
        payload = torch.load(args.payload, map_location="cpu", weights_only=False)
        tick = time.perf_counter()
        rebuilt, detail = fresh_item(
            payload["item"],
            payload["row"],
            payload["stream"],
            perturb.Perturbation(**payload["perturbation"]),
            device=device,
        )
        sync(device)
        report["preparation_seconds"] = time.perf_counter() - tick
        report["geometry"] = detail
        ref, got = payload["item"]["inputs_h"], rebuilt["inputs_h"]
        parity = {
            "image_exact": torch.equal(ref[:3], got[:3]),
            "masks_exact": torch.equal(ref[7:], got[7:]),
            "residual_relative_l2": relative_l2(got[3:6], ref[3:6]),
            "length_relative_l2": relative_l2(got[6], ref[6]),
            "sigma_relative": float(
                (rebuilt["sigma_n"] - payload["item"]["sigma_n"]).abs() / payload["item"]["sigma_n"]
            ),
        }
        report["preprocessing_parity"] = parity
        head = kernel_set.UncertainRecipeHead().eval()
        head.load_state_dict(payload["head"])
        cpu_pred, cpu_grad = gradients(head, payload["batch"], torch.device("cpu"))
        other = copy.deepcopy(head).to(device)
        pred, grad = gradients(other, payload["batch"], device)
        report["prediction_max_abs"] = float((pred - cpu_pred).abs().max())
        report["gradient_relative_l2"] = relative_l2(grad, cpu_grad)
        report["passes"] = (
            parity["image_exact"]
            and parity["masks_exact"]
            and parity["residual_relative_l2"] <= 1e-3
            and parity["length_relative_l2"] <= 1e-5
            and parity["sigma_relative"] <= 1e-3
            and report["prediction_max_abs"] <= 1e-4
            and report["gradient_relative_l2"] <= 1e-3
        )
        # Time the actual training step with tensors already on device, batch 16.
        batch = {k: v.to(device) for k, v in payload["batch"].items()}
        optimizer = torch.optim.Adam(other.parameters(), lr=5e-4)
        other.train()
        elapsed = []
        for step in range(23):
            sync(device)
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            _, loss = batch_loss(other, batch, device)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(other.parameters(), 1)
            if not torch.isfinite(loss) or not torch.isfinite(norm):
                raise ValueError("Nonfinite timed update")
            optimizer.step()
            sync(device)
            if step >= 3:
                elapsed.append(time.perf_counter() - tick)
        report["batch16_seconds_per_step"] = sum(elapsed) / len(elapsed)
        report["samples_per_second"] = 16 / report["batch16_seconds_per_step"]
        if device.type == "cuda":
            report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        report["complete"] = True
        if not report["passes"]:
            raise RuntimeError("§44 parity gate failed; inspect before scaling")
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        save_json(args.out / "summary.json", report)
    print("SMOKE_DONE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
