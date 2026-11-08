#!/usr/bin/env python3
"""§37 fixed RecipeNet fitting experiment; fresh draws are evaluation-only."""

from __future__ import annotations

import argparse
import copy
import json
import random
import signal
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import r27_refiner as r27
import s30_table as tab
import torch
from gamma_wrap import FLOOR
from s36_mps_feasibility import ACTIVE, CHAIN, GDN, ROOT, digest, forward, native_prediction

from gyrorestore import gyrodeblur, hprime, kernel_set, perturb
from gyrorestore.benchmark import K
from gyrorestore.pnp import blind_sigma, restore_pnp
from gyrorestore.recipe_head import FIELDS, SD, labels
from gyrorestore.training.datasets.frames import FramePatches

CONFIG = {
    "frames": 16,
    "steps": 500,
    "batch": 1,
    "lr": 5e-4,
    "clip": 1.0,
    "selection_seed": 3701,
    "order_seed": 3702,
    "bound": 2.5,
    "threads": 4,
    "fit_ratio": 0.10,
    "interference_ratio": 1.10,
    "timeout_seconds": 3600,
}


def fresh_perturbation(p, case):
    """Change only active sensor errors; preserve the observation and all nuisance draws."""
    rng = random.Random(f"s37-fresh-{case}")
    values = []
    for i in ACTIVE:
        z = rng.gauss(0, 1)
        while abs(z) > CONFIG["bound"]:
            z = rng.gauss(0, 1)
        values.append(z * SD[i])
    return replace(p, t_d=values[0], bias=tuple(values[1:4]), dr=tuple(values[4:]))


def order(n, steps):
    rng = random.Random(CONFIG["order_seed"])
    result = []
    while len(result) < steps:
        block = list(range(n))
        rng.shuffle(block)
        result.extend(block)
    return result[:steps]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")
    sidecar(path)


def sidecar(path):
    path.with_name(path.name + ".sha256").write_text(f"{digest(path)}  {path.name}\n")


def fresh_item(item, row, stream, perturbation=None, device="cpu", canonical_support=False):
    """Full-frame re-preprocessing on the fixed observation; no stale gyro-derived maps."""
    case, draw = int(item["case"]), int(item["draw"])
    p = (
        fresh_perturbation(perturb.Perturbation(**row["perturbation"]), case)
        if perturbation is None
        else perturbation
    )
    device = torch.device(device)
    op = r27.operator(case, p, *stream, draw, torch.device("cpu") if canonical_support else device)
    if canonical_support and device.type != "cpu":
        from gyrorestore.operator import MotionBlur

        op = MotionBlur(
            op.homographies.to(device), op.weights.to(device), op.shape, mask=op.mask.to(device)
        )
    # At most ~3 GB stencil cache; one full-frame operator alive at a time.
    op.cache_entries = 250_000_000
    y = row["y"].float()
    light = row["light"].numpy().astype(bool)
    support = op.mask.cpu().numpy() & ~light
    sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), support), FLOOR)
    y = y.to(device)
    solved = restore_pnp(
        y,
        op.forward,
        op.adjoint,
        lambda x, _s: x,
        noise_sigma=sigma,
        mask=torch.from_numpy(support).to(device)[None].expand_as(y),
        stages=1,
        start_sigma=49 / 255,
        cg_steps=300,
        rtol=1e-5,
    )
    if not solved.solves[0].converged:
        raise RuntimeError(f"case {case}: fresh-map CG did not converge")
    f = SimpleNamespace(y=y, op=op, s0=solved.image, light=light)
    maps = tab.inputs_of(f).float()
    top, left = map(int, item["box"])
    # Keep pose quadrature count fixed for the truth-identity assertion; field ignores it.
    geom = hprime.geometry(case, draw, p, (top, left), item["geometry"].count, *stream, K)
    target = labels(asdict(p))
    old_h, _ = hprime.poses(item["geometry"], item["recipe"])
    new_h, _ = hprime.poses(geom, target)
    error = float((hprime.sampled(old_h) - hprime.sampled(new_h)).abs().max())
    if error > 1e-3:
        raise RuntimeError(f"case {case}: fresh draw changed true geometry by {error} px")
    result = item | {
        "inputs_h": maps,
        "sigma_n": torch.tensor(sigma),
        "gyro": torch.from_numpy(tab.gyro_of(case, p, *stream, draw)),
        "recipe": target,
        "geometry": geom,
    }
    return result, {
        "case": case,
        "perturbation": asdict(p),
        "cg_steps": solved.solves[0].iterations,
        "true_geometry_max_error_px": error,
        "input_pose_count": len(op.weights),
    }


def initialized_head():
    torch.manual_seed(0)
    head = kernel_set.UncertainRecipeHead()
    state = torch.load(CHAIN, map_location="cpu", weights_only=False)["state_dict"]
    selected = {
        k.removeprefix("model.recipe."): v
        for k, v in state.items()
        if k.startswith("model.recipe.") and not k.startswith("model.recipe.scale.")
    }
    missing = head.load_state_dict(selected, strict=False)
    assert set(missing.missing_keys) == {"scale.weight", "scale.bias"}
    assert not missing.unexpected_keys
    return head


def gradient_stats(cal, image, head):
    params = tuple(head.parameters())
    vectors = []
    for loss in (cal, image):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        vectors.append(
            torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).flatten()
                    for p, g in zip(params, grads, strict=True)
                ]
            ).detach()
        )
    a, b = vectors
    return {
        "calibration_gradient_norm": float(a.norm()),
        "image_gradient_norm": float(b.norm()),
        "gradient_cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
    }


def train(head, backbone, items, weight, arm, out):
    head.train()
    optimizer = torch.optim.Adam(head.parameters(), lr=CONFIG["lr"])
    tick = time.perf_counter()
    log = out / f"{arm}_steps.jsonl"
    with log.open("w") as fh:
        for step, i in enumerate(order(len(items), CONFIG["steps"])):
            optimizer.zero_grad(set_to_none=True)
            result = forward(head, backbone if arm == "joint" else None, items[i], "cpu", "cpu")
            record = {
                "step": step,
                "case": int(items[i]["case"]),
                "calibration": float(result["cal"].detach()),
                "parameter_mse": float(result["mse"].detach()),
            }
            if arm == "joint":
                loss = result["image"] + weight * result["cal"]
                record["image_l1"] = float(result["image"].detach())
                if step % 100 == 0:
                    record.update(gradient_stats(weight * result["cal"], result["image"], head))
            else:
                loss = result["cal"]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            grads = [p.grad for p in head.parameters() if p.grad is not None]
            if not grads or not all(g.isfinite().all() for g in grads):
                raise ValueError("Missing/nonfinite training gradients")
            record["gradient_norm"] = float(
                torch.nn.utils.clip_grad_norm_(head.parameters(), CONFIG["clip"])
            )
            optimizer.step()
            record["elapsed_seconds"] = time.perf_counter() - tick
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            if (step + 1) % 50 == 0:
                print("TRAIN", arm, json.dumps(record), flush=True)
    checkpoint = out / f"{arm}_last.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "steps": CONFIG["steps"],
            "config": CONFIG,
        },
        checkpoint,
    )
    sidecar(checkpoint)
    sidecar(log)
    return head.eval()


@torch.no_grad()
def evaluate(backbone, heads, items, split, out):
    rows = []
    for item in items:
        case = int(item["case"])
        top, left = map(int, item["box"])
        mask = item["valid"].bool() & item["tile_ok"][None]
        if not mask.any():
            raise ValueError("Empty evaluation mask")
        target = item["sharp"]
        true = native_prediction(item["recipe"][None])[0]
        preds = {"zero": torch.zeros(10), "oracle": true}
        scales = {}
        for name, head in heads.items():
            result = forward(head, None, item, "cpu", "cpu")
            preds[name] = native_prediction(result["pred"])[0]
            _, raw = head.with_scale(
                item["inputs_h"][None], item["sigma_n"][None], item["gyro"][None]
            )
            scales[name] = float(kernel_set.scale_from(raw)[0])
        truth_field = kernel_set.native_field(item["geometry"], case, top, left, 384, true)
        for name, pred in preds.items():
            field = kernel_set.native_field(item["geometry"], case, top, left, 384, pred)
            x = backbone(item["y"][None], field[None], field[None], 100)[0]
            if not x.isfinite().all():
                raise ValueError("Nonfinite restoration")
            error = pred[list(ACTIVE)] - true[list(ACTIVE)]
            mse = float(((x.clamp(0, 1) - target).square() * mask).sum() / (3 * mask.sum()))
            rows.append(
                {
                    "split": split,
                    "case": case,
                    "arm": name,
                    "parameter_mse": float(error.square().mean()),
                    "field_mae_px": float((field - truth_field).abs().mean()),
                    "parameter_error_sd": error.tolist(),
                    "parameter_error_physical": (error * torch.tensor(SD)[list(ACTIVE)]).tolist(),
                    "image_l1": float(((x - target).abs() * mask).sum() / (3 * mask.sum())),
                    "psnr": float(-10 * np.log10(max(mse, 1e-30))),
                    "timing_scale_sd": scales.get(name),
                    "mask_pixels": int(mask.sum()),
                }
            )
        print("EVAL", split, case, flush=True)
    save_json(out / f"{split}_rows.json", rows)
    return rows


def summarize(rows):
    summary = {}
    for split in ("fit", "fresh"):
        arms = {}
        for name in ("zero", "oracle", "initial", "calibration", "joint"):
            subset = [r for r in rows if r["split"] == split and r["arm"] == name]
            arms[name] = {
                key: float(np.mean([r[key] for r in subset]))
                for key in ("parameter_mse", "field_mae_px", "image_l1", "psnr")
            }
            errors = np.array([r["parameter_error_sd"] for r in subset])
            arms[name]["per_field_mse_sd"] = dict(
                zip([FIELDS[i] for i in ACTIVE], (errors**2).mean(0).tolist(), strict=True)
            )
            arms[name]["per_field_mae_sd"] = dict(
                zip([FIELDS[i] for i in ACTIVE], abs(errors).mean(0).tolist(), strict=True)
            )
        for name in ("calibration", "joint"):
            ratio = arms[name]["parameter_mse"] / max(arms["initial"]["parameter_mse"], 1e-12)
            arms[name]["mse_ratio_to_initial"] = ratio
            arms[name]["passes_90pct_reduction"] = ratio <= CONFIG["fit_ratio"]
        flag = all(
            arms["joint"][key] > CONFIG["interference_ratio"] * arms["calibration"][key]
            for key in ("parameter_mse", "field_mae_px")
        )
        summary[split] = {"arms": arms, "joint_interference_flag": flag}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"complete": False, "stage": "prepare", "config": CONFIG}
    started = time.perf_counter()

    def timeout(_sig, _frame):
        raise TimeoutError("§37 one-hour process limit")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(CONFIG["timeout_seconds"])
    try:
        torch.set_num_threads(CONFIG["threads"])
        save_json(args.out / "config.json", CONFIG)
        for source in (
            Path(__file__),
            Path(__file__).with_name("s36_mps_feasibility.py"),
            Path(__file__).parents[1] / "docs/019-hypernet-draft.md",
        ):
            path = args.out / source.name
            path.write_bytes(source.read_bytes())
            sidecar(path)
        report["provenance"] = {
            "gdn_sha256": digest(GDN),
            "recipe_sha256": digest(CHAIN),
            "torch": torch.__version__,
            "script_sha256": digest(__file__),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
        }
        ds = FramePatches(
            str(ROOT / "benchmarks/s32-fast/frames"),
            "train",
            str(ROOT / "repo-data/GyroBlur-Synth"),
        )
        candidates = list(range(len(ds)))
        random.Random(CONFIG["selection_seed"]).shuffle(candidates)
        selected = []
        for i in candidates:
            row = ds.record(i)
            if (
                row["perturbation"]["ois"] == 1
                and labels(row["perturbation"])[list(ACTIVE)].abs().max() <= CONFIG["bound"]
            ):
                selected.append(i)
            if len(selected) == CONFIG["frames"]:
                break
        if len(selected) != CONFIG["frames"]:
            raise ValueError("Not enough eligible training records")
        manifest = [
            {
                "case": int(ds.record(i)["case"]),
                "path": str(ds.paths[i]),
                "sha256": digest(ds.paths[i]),
                "labels": labels(ds.record(i)["perturbation"]).tolist(),
            }
            for i in selected
        ]
        save_json(args.out / "manifest.json", manifest)
        fit = [ds[i] for i in selected]
        fresh, details = [], []
        for i, item in zip(selected, fit, strict=True):
            tick = time.perf_counter()
            new, detail = fresh_item(item, ds.record(i), ds.stream)
            fresh.append(new)
            details.append(detail | {"seconds": time.perf_counter() - tick})
            save_json(args.out / "fresh_manifest.json", details)
            print("PREP", json.dumps(details[-1]), flush=True)
        torch.save({"fit": fit, "fresh": fresh}, args.out / "samples.pt")
        sidecar(args.out / "samples.pt")
        report["preparation_seconds"] = time.perf_counter() - started
        report["stage"] = "training"
        save_json(args.out / "status.json", report)
        backbone = gyrodeblur.load_network(GDN)
        frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
        initial = initialized_head().eval()
        with torch.no_grad():
            initial_losses = [forward(initial, backbone, it, "cpu", "cpu") for it in fit]
        weight = float(
            torch.stack([x["image"] for x in initial_losses]).mean()
            * 0.1
            / torch.stack([x["mse"] for x in initial_losses]).mean()
        )
        del initial_losses
        report["calibration_weight"] = weight
        save_json(args.out / "status.json", report)
        heads = {"initial": initial}
        for arm in ("calibration", "joint"):
            heads[arm] = train(copy.deepcopy(initial), backbone, fit, weight, arm, args.out)
            assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
            assert all(p.grad is None for p in backbone.parameters())
        report["stage"] = "evaluation_locked_checkpoints"
        save_json(args.out / "status.json", report)
        rows = evaluate(backbone, heads, fit, "fit", args.out)
        rows += evaluate(backbone, heads, fresh, "fresh", args.out)
        save_json(args.out / "summary.json", summarize(rows))
        report.update(complete=True, stage="done", backbone_unchanged=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.alarm(0)
        report["elapsed_seconds"] = time.perf_counter() - started
        save_json(args.out / "status.json", report)


if __name__ == "__main__":
    main()
