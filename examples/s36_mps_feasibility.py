#!/usr/bin/env python3
"""§36 mechanics only: RecipeNet calibration/joint CPU, MPS and explicit hybrid smoke."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import signal
import subprocess
import time
from pathlib import Path

import torch

from gyrorestore import gyrodeblur, kernel_set
from gyrorestore.training.datasets.frames import FramePatches

ACTIVE = (0, 1, 2, 3, 7, 8, 9)
ROOT = Path("/Volumes/PortableSSD/Zohar Research")
CHAIN = ROOT / "benchmarks/s32-fast/run_resume/e2e/checkpoints/last.ckpt"
GDN = Path.home() / "thesis/weights/gdn_synth_epoch300.pt"


def digest(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def calibration(pred, raw, target):
    """Only the seven native-path parameters contribute; NLL is not the accuracy metric."""
    err = pred[:, ACTIVE] - target[:, ACTIVE]
    scale = kernel_set.scale_from(raw)
    nll = 0.5 * (err[:, 0] / scale).square() + scale.log()
    return (err[:, 1:].square().sum(1) + nll).mean() / 7, err.square().mean()


def native_prediction(pred):
    keep = pred.new_zeros(10)
    keep[list(ACTIVE)] = 1
    return pred * keep


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def forward(head, backbone, item, device, backbone_device):
    pred, raw = head.with_scale(
        item["inputs_h"][None].to(device),
        item["sigma_n"][None].to(device),
        item["gyro"][None].to(device),
    )
    cal, mse = calibration(pred, raw, item["recipe"][None].to(device))
    out = {"pred": pred, "cal": cal, "mse": mse}
    if backbone is not None:
        top, left = map(int, item["box"])
        field = kernel_set.native_field(
            item["geometry"], int(item["case"]), top, left, 384, native_prediction(pred)[0]
        )[None].to(backbone_device)
        y = item["y"][None].to(backbone_device)
        x = backbone(y, field, field, 100)
        mask = (item["valid"].bool() & item["tile_ok"][None])[None].to(backbone_device)
        if not mask.any():
            raise ValueError("Empty loss mask")
        target = item["sharp"][None].to(backbone_device)
        out["image"] = ((x - target).abs() * mask).sum() / (3 * mask.sum())
        out["x"] = x
    return out


def measure(head, backbone, item, device, backbone_device, weight, optimizer=None):
    head.zero_grad(set_to_none=True)
    sync()
    tick = time.perf_counter()
    out = forward(head, backbone, item, device, backbone_device)
    image_grad_norm = None
    if backbone is not None:
        grads = torch.autograd.grad(
            out["image"], tuple(head.parameters()), retain_graph=True, allow_unused=True
        )
        image_grad_norm = float(
            sum(g.detach().square().sum().cpu() for g in grads if g is not None).sqrt()
        )
        loss = out["image"].to(device) + weight * out["cal"]
    else:
        loss = out["cal"]
    loss.backward()
    grad = torch.cat(
        [
            (torch.zeros_like(p) if p.grad is None else p.grad).detach().cpu().flatten()
            for p in head.parameters()
        ]
    )
    if not torch.isfinite(loss) or not torch.isfinite(grad).all() or grad.norm() == 0:
        raise ValueError("Nonfinite loss/gradients or zero gradient")
    if backbone is not None and any(p.grad is not None for p in backbone.parameters()):
        raise ValueError("Frozen backbone received gradients")
    if optimizer:
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
    sync()
    elapsed = time.perf_counter() - tick
    record = {
        "seconds": elapsed,
        "loss": float(loss.detach().cpu()),
        "parameter_mse": float(out["mse"].detach().cpu()),
        "gradient_norm": float(grad.norm()),
        "image_gradient_norm": image_grad_norm,
    }
    arrays = {"pred": out["pred"].detach().cpu(), "grad": grad}
    if "x" in out:
        arrays["x"] = out["x"].detach().cpu()
    return record, arrays


def compare(ref, actual, r_arrays, a_arrays):
    rg, ag = r_arrays["grad"].double(), a_arrays["grad"].double()
    metrics = {
        "prediction_max_abs": float((r_arrays["pred"] - a_arrays["pred"]).abs().max()),
        "loss_relative": abs(ref["loss"] - actual["loss"]) / max(abs(ref["loss"]), 1e-12),
        "gradient_relative_l2": float((rg - ag).norm() / rg.norm().clamp_min(1e-12)),
        "gradient_cosine": float(torch.nn.functional.cosine_similarity(rg, ag, dim=0)),
    }
    if "x" in r_arrays:
        metrics["output_max_abs"] = float((r_arrays["x"] - a_arrays["x"]).abs().max())
    metrics["pass"] = (
        metrics["prediction_max_abs"] <= 1e-4
        and metrics["loss_relative"] <= 1e-3
        and metrics["gradient_relative_l2"] <= 0.05
        and metrics["gradient_cosine"] >= 0.99
        and metrics.get("output_max_abs", 0) <= 2e-3
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for source in (Path(__file__), Path(__file__).parents[1] / "docs/019-hypernet-draft.md"):
        target = args.out / source.name
        target.write_bytes(source.read_bytes())
        (args.out / (source.name + ".sha256")).write_text(f"{digest(target)}  {target.name}\n")
    report = {
        "scope": "mechanics_only",
        "complete": False,
        "runs": {},
        "torch": torch.__version__,
        "platform": platform.platform(),
        "mps_available": torch.backends.mps.is_available(),
        "implicit_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "unset"),
    }

    def save():
        path = args.out / "result.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        path.with_suffix(".json.sha256").write_text(f"{digest(path)}  {path.name}\n")

    def timeout(_signum, _frame):
        raise TimeoutError("§36 hard 20-minute budget reached")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(1200)
    try:
        if report["implicit_fallback"] == "1":
            raise ValueError("Disable implicit MPS fallback for an explicit backend measurement")
        torch.set_num_threads(4)
        torch.manual_seed(0)
        report["provenance"] = {
            "gdn_sha256": digest(GDN),
            "recipe_sha256": digest(CHAIN),
            "script_sha256": digest(__file__),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
        }
        tick = time.perf_counter()
        ds = FramePatches(
            str(ROOT / "benchmarks/s32-fast/frames"),
            "train",
            str(ROOT / "repo-data/GyroBlur-Synth"),
            field=False,
        )
        indices = []
        for i in range(len(ds)):
            if float(ds.record(i)["perturbation"]["ois"]) == 1.0:
                indices.append(i)
            if len(indices) == 2:
                break
        if len(indices) != 2:
            raise ValueError("Need two existing OIS=1 training records")
        items = [ds[i] for i in indices]
        report["records"] = [
            {"case": int(it["case"]), "path": str(ds.paths[i]), "sha256": digest(ds.paths[i])}
            for i, it in zip(indices, items, strict=True)
        ]
        state = torch.load(CHAIN, map_location="cpu", weights_only=False)["state_dict"]
        base = kernel_set.UncertainRecipeHead()
        recipe = {
            k.removeprefix("model.recipe."): v
            for k, v in state.items()
            if k.startswith("model.recipe.") and not k.startswith("model.recipe.scale.")
        }
        loaded = base.load_state_dict(recipe, strict=False)
        assert set(loaded.missing_keys) == {"scale.weight", "scale.bias"}
        assert not loaded.unexpected_keys
        backbone = gyrodeblur.load_network(GDN)
        frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
        with torch.no_grad():
            initial = forward(base, backbone, items[0], "cpu", "cpu")
        weight = float(0.1 * initial["image"] / initial["mse"].clamp_min(1e-12))
        report["calibration_weight"] = weight
        report["load_and_initial_forward_seconds"] = time.perf_counter() - tick
        save()
        for arm in ("calibration", "joint"):
            references = None
            modes = [("cpu", "cpu")]
            if report["mps_available"]:
                modes += [("mps", "mps")]
                if arm == "joint":
                    modes += [("mps", "cpu")]
            for device, bd in modes:
                name = f"{arm}_{device}_{bd}"
                result = report["runs"][name] = {}
                try:
                    head = copy.deepcopy(base).to(device).train()
                    net = backbone.to(bd) if arm == "joint" else None
                    record, arrays = measure(head, net, items[0], device, bd, weight)
                    result["initial"] = record
                    if device == "cpu":
                        references = record, arrays
                    else:
                        result["parity"] = compare(*references[:1], record, references[1], arrays)
                    optimizer = torch.optim.Adam(head.parameters(), lr=5e-4)
                    result["steps"] = []
                    for step in range(3):
                        rec, _ = measure(head, net, items[step % 2], device, bd, weight, optimizer)
                        result["steps"].append(rec)
                        save()
                    times = [r["seconds"] for r in result["steps"][1:]]
                    result["projected_500_batch1_steps_minutes"] = (
                        sum(times) / len(times) * 500 / 60
                    )
                    result["status"] = "completed"
                    if device == "mps":
                        result["mps_driver_allocated_bytes_at_end"] = (
                            torch.mps.driver_allocated_memory()
                        )
                except (RuntimeError, NotImplementedError) as exc:
                    result["status"] = "backend_error"
                    result["error"] = str(exc)
                finally:
                    backbone.cpu()
                    assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
                    result["backbone_unchanged"] = True
                    save()
                    print(name, json.dumps(result), flush=True)
        report["complete"] = True
    except Exception as exc:
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        save()


if __name__ == "__main__":
    main()
