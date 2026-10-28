#!/usr/bin/env python3
"""019 §31 RecipeNet v2 (gyrorestore.recipe_head): decoupled training on the known S perturbations,
and gate R. Records: s30_table shards (`train*.pt` = tables and inputs-only; `held*.pt`), dicts with
inputs (9×180×320 fp16), sigma_n, gyro (3×64 model rates, rad/s), perturbation (asdict), k, case.

    python examples/s31_recipe.py train --data DIR --out DIR --steps 6000 --batch 32
    python examples/s31_recipe.py gate-r --data DIR --ckpt DIR/recipe.pt --record F.json [--restore]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from head_cache import valid  # noqa: E402
from s30_predictor import bootstrap, log_every, overfit  # noqa: E402

from gyrorestore.recipe_head import FIELDS, RecipeHead, labels, to_correction  # noqa: E402

GATE_K = 0.15  # R-a on k > 0.15, R-b no-harm on k < 0.15 (and S50)
NO_HARM_DB = -0.05


def load(folder, split):
    """All valid `{split}*.pt` shards (tables and inputs-only), minus the old-grid quant shards."""
    rows = []
    for path in sorted(p for p in Path(folder).glob(f"{split}*.pt") if not p.stem.endswith("_hp")):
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
    dev = next(model.parameters()).device
    with torch.no_grad():
        return torch.cat([model(*(t.to(dev) for t in batch(rows[i : i + size])[:3])).cpu()
                          for i in range(0, len(rows), size)])  # fmt: skip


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
    every, losses, log = log_every(args.steps), [], []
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
    gap = overfit(log, "train_mse", "held_mse", args.steps)
    print("OVERFIT_GAP", str(gap).lower(), flush=True)
    rec = {"params": params, "overfit_gap": gap, "log": log}
    (args.out / "recipe_log.json").write_text(json.dumps(rec, indent=1))
    print("PARAMS", params, "TRAIN_DONE", flush=True)


def held_deltas(rows, model, ctx):
    """Per held table row: PSNR of the 1-step early stop on H′ (the row's operator with RecipeNet's
    correction) minus on H, both through restore_pnp (s30_table.node at (49, 1)) on the row's own
    crop (crop_case at its stored box; full rows: s0=None, gamma_wrap.dpir exactly)."""
    import r27_refiner as r27
    import s30_table as tab

    from gyrorestore import perturb

    dru, starts, st, _, device = ctx
    out = []
    for r, pred in zip(rows, predict(model, rows), strict=True):
        corr = to_correction(pred)

        def corrected(case, p, draw=r["draw"], corr=corr):
            return r27.operator(case, perturb.corrected(p, corr), starts, st, draw, device)

        psnr = []
        for op_fn in (None, corrected):
            yc, cop, cs, sc, sigma_n, s0, _ = tab.crop_case(r["case"], r["draw"], *ctx,
                                                            op_fn=op_fn, box=r["box"])  # fmt: skip
            s0 = None if tuple(r["box"]) == (0, 0, *tab.SHAPE) else s0
            x = tab.node(yc, cop, cs, dru, sigma_n, 49, 1.0, s0)
            psnr.append(tab.gyroblur_metrics(x.cpu(), sc)["psnr_db"])
        out.append(psnr[1] - psnr[0])
    return np.array(out)


def s50_deltas(model, ctx, cases):
    """S50 (k = 0, the fair path; test_k0_is_the_s50_fair_path): full-frame 1-step early stop on H′
    minus on H, RecipeNet fed the frame's own inputs, σ_n and gyro."""
    import r27_refiner as r27
    import s30_table as tab
    import s31_chain

    from gyrorestore import perturb

    dru, starts, st, mats, device = ctx
    p0, out = perturb.Perturbation(), []
    for case in cases:
        noisy, sharp = r27.observed(case, p0, mats)
        y = noisy.permute(2, 0, 1).float().contiguous().to(device)
        light = tab.light_y(noisy)
        f, z, maps, sigma_n = s31_chain.frame(y, light, r27.operator(case, p0, starts, st, 0,
                                                                      device), dru)  # fmt: skip
        gyro = torch.as_tensor(tab.gyro_of(case, p0, starts, st, 0))[None]
        with torch.no_grad():
            dev = next(model.parameters()).device
            corr = to_correction(model(maps.to(dev), sigma_n.to(dev), gyro.to(dev))[0].cpu())
        op = r27.operator(case, perturb.corrected(p0, corr), starts, st, 0, device)
        _, z2, _, _ = s31_chain.frame(y, light, op, dru)
        out.append(tab.gyroblur_metrics(z2.cpu(), sharp)["psnr_db"]
                   - tab.gyroblur_metrics(z.cpu(), sharp)["psnr_db"])  # fmt: skip
    return np.array(out)


def restoration_gate(rows, model, ctx, s50_cases):
    """Gate R, restoration part (pre-registered §31, auditor Q2): Δ = PSNR(H′) − PSNR(H) of the
    1-step early stop through restore_pnp, paired case bootstrap (s30_predictor.bootstrap).
    - R-a: held rows with k > GATE_K, pass iff CI low > 0.
    - R-b: held rows with k < GATE_K, no-harm iff CI low ≥ NO_HARM_DB.
    - S50: the 50 S50 frames (k = 0), no-harm iff CI low ≥ NO_HARM_DB.
    Adoption (R_pass) = R-a AND R-b AND S50; otherwise RecipeNet = identity downstream."""
    delta, k = held_deltas(rows, model, ctx), np.array([float(r["k"]) for r in rows])
    cases = np.array([r["case"] for r in rows])
    rec = {}
    for name, band in (("R_a", k > GATE_K), ("R_b", k < GATE_K)):
        rec[name] = bootstrap(delta[band], cases[band]) if band.any() else None
    s50 = s50_deltas(model, ctx, s50_cases)
    rec["S50"] = bootstrap(s50, np.arange(len(s50))) if len(s50) else None
    rec["R_a_pass"] = rec["R_a"] is not None and rec["R_a"]["ci95"][0] > 0
    rec["R_b_pass"] = rec["R_b"] is not None and rec["R_b"]["ci95"][0] >= NO_HARM_DB
    rec["S50_pass"] = rec["S50"] is not None and rec["S50"]["ci95"][0] >= NO_HARM_DB
    rec["R_pass"] = rec["R_a_pass"] and rec["R_b_pass"] and rec["S50_pass"]
    return rec


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate_r(args):
    held = load(args.data, "held")
    model = RecipeHead()
    model.load_state_dict(torch.load(args.ckpt, weights_only=True))
    model.eval()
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
    if getattr(args, "restore", False):
        from monitor_cache import smoke_dev
        from s30_predictor import context
        from s30_predictor import load as table_load

        rows = table_load(args.data, "held")[: args.limit]
        model.to(args.device)
        s50_cases = smoke_dev(50)[: args.s50_limit]
        rec |= restoration_gate(rows, model, context(torch.device(args.device)), s50_cases)
        shards = sorted(Path(args.data).glob("held_[0-9][0-9][0-9].pt"))
        shards += sorted(Path(args.data).glob("held_full_[0-9][0-9][0-9].pt"))
        rec["sha256"] = {"ckpt": sha256(args.ckpt), **{p.name: sha256(p) for p in shards}}
        print("GATE_R", json.dumps({k: rec[k] for k in ("R_a", "R_b", "S50", "R_pass")}),
              flush=True)  # fmt: skip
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
    g.add_argument("--restore", action="store_true", help="the restoration gate (R-a, R-b, S50)")
    g.add_argument("--limit", type=int, help="held rows (smoke)")
    g.add_argument("--s50-limit", type=int, default=50, help="S50 frames (smoke)")
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    {"train": train, "gate-r": gate_r}[args.cmd](args)


if __name__ == "__main__":
    main()
