"""Protocol 007's fixed-budget controlled pilot; eight learned scalars, no CNN training."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import binary_erosion
from skimage.metrics import structural_similarity

from gyrorestore.intake import sha256
from gyrorestore.ircnn import CHECKPOINT_SHA256, load_stages
from gyrorestore.metrics import image_metrics
from gyrorestore.motion_field import from_exposure
from gyrorestore.operator import MotionBlur
from gyrorestore.penalty import PenaltyHQS
from gyrorestore.pnp import schedule
from gyrorestore.synthetic import make_example

CONFIG = {
    "train_seeds": list(range(71000, 71008)),
    "validation_seeds": list(range(72000, 72004)),
    "evaluation_seeds": list(range(73000, 73004)),
    "size": 32,
    "noise_sigma": 0.01,
    "epochs": 8,
    "learning_rate": 0.03,
    "stages": 8,
    "cg_steps": 100,
    "seed": 7007,
    "shared_grid": [0.25, 0.5, 1.0, 2.0, 4.0],
}


def pairs(seeds, device):
    """Independent renderer creates targets/observations; original gyro code supplies A."""
    result = []
    for seed in seeds:
        e = make_example(seed, size=CONFIG["size"], noise_std=CONFIG["noise_sigma"])
        field = from_exposure(
            e.times.numpy(), e.gyro.numpy(), e.intrinsics.numpy(), e.operator.shape, 0.01, 0.05
        )
        op = field.operator()
        op = MotionBlur(
            op.homographies.to(device), op.weights.to(device), op.shape, mask=op.mask.to(device)
        )
        result.append((seed, e.observed.to(device), e.sharp.to(device), op))
    return result


def frozen_hash(model):
    digest = hashlib.sha256()
    for weight in model.denoisers.state_dict().values():
        digest.update(weight.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, data, *, multiplier=None):
    """Every ID retained; failures get input fallback, and cannot win validation selection."""
    rows = []
    with torch.no_grad():
        for seed, observed, sharp, op in data:
            started = perf_counter()
            before = dict(op.calls)
            failure, records = None, []
            try:
                output, records = model(observed, op, multiplier=multiplier, diagnostics=True)
            except RuntimeError as error:
                output, failure = observed, str(error)
            output = output.cpu()
            elapsed = perf_counter() - started
            mask = op.mask[None].cpu()
            metrics = image_metrics(output, sharp.cpu(), mask)
            interior = binary_erosion(mask[0].numpy(), structure=np.ones((7, 7)))
            if not interior.any():
                raise ValueError("no common valid seven-pixel SSIM windows")
            _, ssim_map = structural_similarity(
                sharp.cpu().numpy()[0], output.numpy()[0], data_range=1.0, win_size=7, full=True
            )
            metrics["ssim"] = float(ssim_map[interior].mean())
            rows.append(
                {
                    "id": seed,
                    "metrics": metrics,
                    "failure": failure,
                    "wall_seconds": elapsed,
                    "cg_iterations": [r["iterations"] for r in records],
                    "operator_calls": {k: op.calls[k] - before[k] for k in before},
                }
            )
    return {
        "rows": rows,
        "mean_mse": float(np.mean([r["metrics"]["mse"] for r in rows])),
        "failures": sum(r["failure"] is not None for r in rows),
    }


def run(checkpoint, output, *, device="mps", resume=None, stop_after_epochs=None):
    """Save scalar/Adam state after every epoch; evaluate only once training is complete."""
    if stop_after_epochs is not None and not 1 <= stop_after_epochs <= CONFIG["epochs"]:
        raise ValueError("stop epoch is outside the frozen budget")
    torch.manual_seed(CONFIG["seed"])
    _, levels = schedule(CONFIG["noise_sigma"], CONFIG["stages"])
    model = PenaltyHQS(
        load_stages(checkpoint, levels, device=device),
        noise_sigma=CONFIG["noise_sigma"],
        cg_steps=CONFIG["cg_steps"],
    ).to(device)
    original_hash = frozen_hash(model)
    source_hashes = {
        name: sha256(Path(__file__).with_name(name))
        for name in [
            "penalty_study.py",
            "penalty.py",
            "ircnn.py",
            "solver.py",
            "motion_field.py",
            "synthetic.py",
            "operator.py",
            "pnp.py",
        ]
    }
    optimizer = torch.optim.Adam([model.theta], lr=CONFIG["learning_rate"])
    train, validation = (
        pairs(CONFIG["train_seeds"], device),
        pairs(CONFIG["validation_seeds"], device),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if resume is None:
        initial = evaluate(model, validation)
        if initial["failures"]:
            raise RuntimeError("fixed baseline failed validation; training not started")
        state = {
            "config": CONFIG,
            "source_hashes": source_hashes,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "epoch": 0,
            "best_epoch": 0,
            "best_mse": initial["mean_mse"],
            "best_theta": model.theta.detach().cpu().clone(),
            "history": [],
            "frozen_denoiser_hash": original_hash,
        }
    else:
        state = torch.load(resume, weights_only=True, map_location="cpu")
        if (
            state["config"] != CONFIG
            or state["source_hashes"] != source_hashes
            or state["checkpoint_sha256"] != CHECKPOINT_SHA256
            or state["frozen_denoiser_hash"] != original_hash
        ):
            raise ValueError("resume configuration/checkpoint differs")
        with torch.no_grad():
            model.theta.copy_(state["theta"].to(device))
        optimizer.load_state_dict(state["optimizer"])
    end = CONFIG["epochs"] if stop_after_epochs is None else stop_after_epochs
    if end <= state["epoch"]:
        raise ValueError("resume must advance the saved epoch")
    for epoch in range(state["epoch"], end):
        started = perf_counter()
        losses, gradients = [], []
        for _, observed, sharp, op in train:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(observed, op)
            loss = (prediction - sharp)[op.mask[None]].square().mean()
            loss.backward()
            if model.theta.grad is None or not model.theta.grad.isfinite().all():
                raise RuntimeError("nonfinite or missing penalty gradients")
            losses.append(float(loss.detach()))
            gradients.append(model.theta.grad.detach().cpu().tolist())
            optimizer.step()
        validation_result = evaluate(model, validation)
        if validation_result["failures"] or frozen_hash(model) != original_hash:
            raise RuntimeError("validation failed or frozen denoiser changed")
        score = validation_result["mean_mse"]
        if score < state["best_mse"]:
            state.update(
                best_mse=score, best_epoch=epoch + 1, best_theta=model.theta.detach().cpu().clone()
            )
        state["history"].append(
            {
                "epoch": epoch + 1,
                "training_mse": float(np.mean(losses)),
                "validation_mse": score,
                "gradients": gradients,
                "wall_seconds": perf_counter() - started,
            }
        )
        state.update(
            epoch=epoch + 1,
            theta=model.theta.detach().cpu().clone(),
            optimizer=optimizer.state_dict(),
        )
        torch.save(state, output / "checkpoint.tmp")
        (output / "checkpoint.tmp").replace(output / "checkpoint.pt")
        print(json.dumps({"epoch": epoch + 1, "validation_mse": score}), flush=True)
    report = {
        "status": "paused" if end < CONFIG["epochs"] else "complete",
        "config": CONFIG,
        "device": device,
        "best_epoch": state["best_epoch"],
        "history": state["history"],
        "frozen_denoiser_hash": original_hash,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "source_hashes": source_hashes,
        "scope": "controlled procedural pilot; not public-dataset or near-SOTA evidence",
    }
    if report["status"] == "complete":
        grid = {
            str(value): evaluate(model, validation, multiplier=value)
            for value in CONFIG["shared_grid"]
        }
        eligible = [key for key, value in grid.items() if not value["failures"]]
        shared = min(eligible, key=lambda key: grid[key]["mean_mse"])
        with torch.no_grad():
            model.theta.copy_(state["best_theta"].to(device))
        # No evaluation examples or metrics enter training/checkpoint selection above.
        evaluation = pairs(CONFIG["evaluation_seeds"], device)
        report.update(
            shared_grid=grid,
            selected_shared_multiplier=float(shared),
            learned_multipliers=model.multipliers().detach().cpu().tolist(),
            evaluations={
                "fixed": evaluate(model, evaluation, multiplier=1),
                "shared": evaluate(model, evaluation, multiplier=float(shared)),
                "learned": evaluate(model, evaluation),
            },
        )
        torch.save(
            {
                "theta": state["best_theta"],
                "config": CONFIG,
                "checkpoint_sha256": CHECKPOINT_SHA256,
            },
            output / "selected.pt",
        )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
