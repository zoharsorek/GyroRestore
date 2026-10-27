#!/usr/bin/env python3
"""019 §30 step 2: train / evaluate the learned (σ, c) predictor on precomputed loss tables
(auditor amendments f202e64). Records come from examples/s30_table.py: `{split}_*.pt` shards of
dicts with inputs (9×180×320 fp16), sigma_n (blind noise σ, the scalar input), k, case,
table_l1 / table_psnr (GRID_SIGMA × GRID_C). Held: crop (held_*) or full (held_full_*).

Folds hold out a k band: a = k < 0.15, b = k > 1.25, none = nothing. Training uses the train shards
outside the band; the held-band loss and gate 1 use the held shards inside it.

    python examples/s30_predictor.py train --data DIR --fold a --steps 3000 --out DIR
    python examples/s30_predictor.py fixed --data DIR --fold a
    python examples/s30_predictor.py gate1 --data DIR --fold a --ckpt DIR/predictor.pt --record F
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from head_cache import valid  # noqa: E402

from gyrorestore.predictor import (  # noqa: E402
    GRID_C,
    GRID_SIGMA,
    LOG_C,
    LOG_S,
    ParamPredictor,
    interp_table,
)

BANDS = {"a": lambda k: k < 0.15, "b": lambda k: k > 1.25, "none": lambda k: False}
GATE_DB, FINE = 0.2, 61


def load(folder, split):
    rows = []
    for path in sorted(Path(folder).glob(f"{split}_*.pt")):
        assert valid(path), path
        rows += torch.load(path, weights_only=False)
    return rows


def in_band(rows, fold, inside):
    band = BANDS[fold]
    return [r for r in rows if bool(band(r["k"])) == inside]


def stack(rows, key):
    return torch.stack([torch.as_tensor(r[key]).float() for r in rows])


def fixed_point(tables):
    """argmin over a fine log grid (grid nodes included) of the mean interpolated table value."""
    s = torch.cat(
        [LOG_S, torch.linspace(float(LOG_S[0]), float(LOG_S[-1]), FINE, dtype=LOG_S.dtype)]
    )
    c = torch.cat(
        [LOG_C, torch.linspace(float(LOG_C[0]), float(LOG_C[-1]), FINE, dtype=LOG_C.dtype)]
    )
    t = tables.double()
    best = None
    for ls in s.unique():
        for lc in c.unique():
            n = len(t)
            m = float(interp_table(t, ls.expand(n), lc.expand(n)).mean())
            if best is None or m < best[0]:
                best = (m, float(ls), float(lc))
    return best[1], best[2]


def bootstrap(gain, cases, resamples=1000):
    """Frame (case) bootstrap of the mean gain: resample cases, average all their samples."""
    gain, cases = np.asarray(gain, np.float64), np.asarray(cases)
    ids = np.unique(cases)
    per = {c: gain[cases == c] for c in ids}
    rng = np.random.default_rng(0)
    boot = [
        np.concatenate([per[c] for c in rng.choice(ids, len(ids))]).mean() for _ in range(resamples)
    ]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"n": len(gain), "cases": len(ids), "mean_db": float(gain.mean()),
            "median_db": float(np.median(gain)), "ci95": [float(lo), float(hi)]}  # fmt: skip


def gate_unpassable(own_gap_db):
    return own_gap_db < GATE_DB


def predict(model, rows, batch=32):
    out_s, out_c = [], []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            part = rows[i : i + batch]
            s, c = model(stack(part, "inputs"), torch.tensor([r["sigma_n"] for r in part]))
            out_s.append(s)
            out_c.append(c)
    return torch.cat(out_s), torch.cat(out_c)


def train(args):
    torch.manual_seed(0)
    rows = in_band(load(args.data, "train"), args.fold, inside=False)
    held = in_band(load(args.data, "held"), args.fold, inside=True) if args.fold != "none" else []
    model = ParamPredictor()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen = torch.Generator().manual_seed(0)
    log_every = max(1, args.steps // 10)
    losses = []
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(rows), (min(args.batch, len(rows)),), generator=gen).tolist()
        part = [rows[i] for i in idx]
        ls, lc = model(stack(part, "inputs"), torch.tensor([r["sigma_n"] for r in part]))
        loss = interp_table(stack(part, "table_l1"), ls, lc).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % log_every == 0 or step == args.steps:
            ls, lc = ls.detach(), lc.detach()
            log = {"step": step, "train_l1": float(np.mean(losses[-log_every:])),
                   "sigma255": float(ls.exp().mean()), "c": float(lc.exp().mean())}  # fmt: skip
            if held:
                hs, hc = predict(model, held)
                log["held_l1"] = float(interp_table(stack(held, "table_l1"), hs, hc).mean())
            print("LOG", json.dumps(log), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "predictor.pt")
    params = sum(p.numel() for p in model.parameters())
    print("PARAMS", params, "TRAIN_DONE", flush=True)


def fixed(args):
    rows = in_band(load(args.data, "train"), args.fold, inside=False)
    ls, lc = fixed_point(stack(rows, "table_l1"))
    print("FIXED", json.dumps({"fold": args.fold, "sigma255": math.exp(ls), "c": math.exp(lc)}))
    return ls, lc


def clamp_share(log_sigma, log_c):
    """Flag (amendment 27 Oct, no pass/fail): share of predictions within 1 % of each grid clamp."""
    sig, c = log_sigma.exp(), log_c.exp()  # σ in ×1/255 units, as GRID_SIGMA
    lo_s, hi_s, lo_c, hi_c = GRID_SIGMA[0], GRID_SIGMA[-1], GRID_C[0], GRID_C[-1]
    return {
        "sigma_low": float((sig <= lo_s * 1.01).double().mean()),
        "sigma_high": float((sig >= hi_s * 0.99).double().mean()),
        "c_low": float((c <= lo_c * 1.01).double().mean()),
        "c_high": float((c >= hi_c * 0.99).double().mean()),
    }


def gate1(args):
    train_rows = in_band(load(args.data, "train"), args.fold, inside=False)
    held = in_band(load(args.data, "held"), args.fold, inside=True)
    if not held:
        print("GATE1_EMPTY_BAND", args.fold, flush=True)
        return None
    fs, fc = fixed_point(stack(train_rows, "table_l1"))
    os_, oc = fixed_point(stack(held, "table_l1"))  # the held band's own (in-sample) fixed
    psnr, l1 = stack(held, "table_psnr").double(), stack(held, "table_l1").double()
    n = len(held)

    def at(table, s, c):
        return interp_table(table, torch.as_tensor(s).expand(n), torch.as_tensor(c).expand(n))

    model = ParamPredictor()
    model.load_state_dict(torch.load(args.ckpt, weights_only=True))
    ps, pc = predict(model, held)
    pred, base, own = at(psnr, ps.double(), pc.double()), at(psnr, fs, fc), at(psnr, os_, oc)
    oracle = psnr.flatten(1).max(1).values
    gain = (pred - base).numpy()
    cases = [r["case"] for r in held]
    own_gap = float((own - base).mean())
    rec = {
        "fold": args.fold,
        "fixed_train_band": {"sigma255": math.exp(fs), "c": math.exp(fc)},
        "fixed_held_band_in_sample": {"sigma255": math.exp(os_), "c": math.exp(oc)},
        "gain_psnr": bootstrap(gain, cases),
        "gain_l1": float((at(l1, ps.double(), pc.double()) - at(l1, fs, fc)).mean()),
        "own_fixed_gap_db": own_gap,
        "share_of_own_gap_closed": float(gain.mean() / own_gap) if own_gap else None,
        "oracle_gap_db": float((oracle - base).mean()),
        "share_of_oracle_gap_closed": float(gain.mean() / float((oracle - base).mean())),
        "gate_unpassable": gate_unpassable(own_gap),
        "pred_sigma255_mean": float(ps.exp().mean()),
        "pred_c_mean": float(pc.exp().mean()),
        "clamp_share": clamp_share(ps, pc),
    }
    g = rec["gain_psnr"]
    rec["pass"] = g["mean_db"] >= GATE_DB and g["ci95"][0] > 0
    if rec["gate_unpassable"]:
        print("GATE_UNPASSABLE", f"{own_gap:.3f}", flush=True)
    print("GATE1", json.dumps(rec), flush=True)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "fixed", "gate1"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--fold", choices=tuple(BANDS), required=True)
    t = sub.choices["train"]
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--batch", type=int, default=32)
    g = sub.choices["gate1"]
    g.add_argument("--ckpt", type=Path, required=True)
    g.add_argument("--record", type=Path)
    args = parser.parse_args()
    {"train": train, "fixed": fixed, "gate1": gate1}[args.cmd](args)


if __name__ == "__main__":
    main()
