#!/usr/bin/env python3
"""019 §31 RecipeNet v2 (gyrorestore.recipe_head): decoupled training on the known S perturbations,
and gate R. Records: s30_table shards (`train*.pt` = tables and inputs-only; `held*.pt`), dicts with
inputs (9×180×320 fp16), sigma_n, gyro (3×64 model rates, rad/s), perturbation (asdict), k, case.

    python examples/s31_recipe.py train --data DIR --out DIR --steps 6000 --batch 32
    python examples/s31_recipe.py gate-r --data DIR --ckpt DIR/recipe.pt --record F.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from head_cache import valid  # noqa: E402
from s30_predictor import bootstrap  # noqa: E402, F401  (restoration_gate's paired case bootstrap)

from gyrorestore.recipe_head import FIELDS, RecipeHead, labels  # noqa: E402

GATE_K = 0.15  # R-a on k > 0.15, R-b no-harm on k < 0.15 (and S50)
NO_HARM_DB = -0.05


def load(folder, split):
    """All valid `{split}*.pt` shards (tables and inputs-only), minus the old-grid quant shards."""
    rows = []
    for path in sorted(Path(folder).glob(f"{split}*.pt")):
        if "quant" in path.name:
            continue
        assert valid(path), path
        rows += torch.load(path, weights_only=False)
    return rows


def batch(rows):
    inputs = torch.stack([torch.as_tensor(r["inputs"]).float() for r in rows])
    sigma = torch.tensor([float(r["sigma_n"]) for r in rows])
    gyro = torch.stack([torch.as_tensor(r["gyro"]).float() for r in rows])
    target = torch.stack([labels(r["perturbation"]) for r in rows])
    return inputs, sigma, gyro, target


def predict(model, rows, size=32):
    with torch.no_grad():
        return torch.cat([model(*batch(rows[i : i + size])[:3]) for i in range(0, len(rows), size)])


def explained(pred, target):
    """Per-field share of label variance explained, 1 − MSE / Var (0 = the identity recipe's MSE
    when labels are zero-mean)."""
    mse, var = (pred - target).square().mean(0), target.var(0, unbiased=False).clamp_min(1e-12)
    return {f: float(1 - m / v) for f, m, v in zip(FIELDS, mse, var, strict=True)}


def train(args):
    torch.manual_seed(0)
    rows, held = load(args.data, "train"), load(args.data, "held")
    model = RecipeHead()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen = torch.Generator().manual_seed(0)
    every, losses, log = max(1, args.steps // 20), [], []
    for step in range(1, args.steps + 1):  # no dihedral aug: a flip changes the recipe
        idx = torch.randint(len(rows), (min(args.batch, len(rows)),), generator=gen).tolist()
        inputs, sigma, gyro, target = batch([rows[i] for i in idx])
        loss = (model(inputs, sigma, gyro) - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % every == 0 or step == args.steps:
            entry = {"step": step, "train_mse": float(np.mean(losses[-every:]))}
            if held:
                p, t = predict(model, held), batch(held)[3]
                entry["held_mse"] = float((p - t).square().mean())
                entry["held_explained"] = explained(p, t)
            log.append(entry)
            print("LOG", json.dumps(entry), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "recipe.pt")
    params = sum(p.numel() for p in model.parameters())
    (args.out / "recipe_log.json").write_text(json.dumps({"params": params, "log": log}, indent=1))
    print("PARAMS", params, "TRAIN_DONE", flush=True)


def restoration_gate(rows, model, **restore):
    """Gate R, restoration part (pre-registered §31; wired once perturb.corrected exists): per held
    sample, the 1-step early stop through restore_pnp on H′ (the operator rebuilt with the predicted
    correction applied) vs on H (the perturbed model operator), PSNR vs sharp.
    - R-a: Δ = PSNR(H′) − PSNR(H) on k > GATE_K, paired case bootstrap (bootstrap(gain, cases)),
      pass iff CI low > 0.
    - R-b: the same Δ on k < GATE_K, no-harm iff CI low ≥ NO_HARM_DB (and S50 likewise, run apart).
    Adoption = R-a AND R-b; otherwise RecipeNet = identity downstream."""
    raise NotImplementedError("needs the corrected operator (fork A) and the restore path")


def gate_r(args):
    held = load(args.data, "held")
    model = RecipeHead()
    model.load_state_dict(torch.load(args.ckpt, weights_only=True))
    pred, target = predict(model, held), batch(held)[3]
    k = torch.tensor([float(r["k"]) for r in held])
    hi = k > GATE_K
    rec = {
        "n": len(held),
        "explained": explained(pred, target),
        "explained_k_gt": explained(pred[hi], target[hi]) if hi.sum() > 1 else None,
        "held_mse": float((pred - target).square().mean()),
    }
    print("GATE_R_DESCRIPTIVE", json.dumps(rec), flush=True)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    g = sub.add_parser("gate-r")
    g.add_argument("--data", type=Path, required=True)
    g.add_argument("--ckpt", type=Path, required=True)
    g.add_argument("--record", type=Path)
    args = parser.parse_args()
    {"train": train, "gate-r": gate_r}[args.cmd](args)


if __name__ == "__main__":
    main()
