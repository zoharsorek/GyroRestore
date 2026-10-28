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
    python examples/s30_predictor.py gate1c --data DIR --v1 DIR --root V1CAL --ckpt P --record F

Gates are scored through restore_pnp (s30_table.node / gamma_wrap.dpir), never the shared-solve
tables (auditor, 27 Oct); table-interpolated numbers are descriptive.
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


def load(folder, split, tags=("", "_full")):
    """Table shards only ({split}_NNN / {split}_full_NNN); _quant and _inputs shards are not."""
    rows = []
    paths = [p for t in tags for p in Path(folder).glob(f"{split}{t}_[0-9][0-9][0-9].pt")]
    for path in sorted(paths):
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


def log_every(steps):
    """Held loss every 500 steps on a full run (auditor, 28 Oct); ~20 points on a short one."""
    return 500 if steps >= 1000 else max(1, steps // 20)


def overfit(log, train_key, held_key, total):
    """§27's overfit-gap rule (r27_refiner.overfit_gap), descriptive; None without a held curve."""
    pts = [e for e in log if held_key in e]
    if len(pts) < 2:
        return None
    import r27_refiner as r27

    return r27.overfit_gap([e["step"] for e in pts], [e[train_key] for e in pts],
                           [e[held_key] for e in pts], total)  # fmt: skip


def train(args):
    torch.manual_seed(0)
    rows = in_band(load(args.data, "train"), args.fold, inside=False)
    held = in_band(load(args.data, "held"), args.fold, inside=True)
    if args.fold == "none":  # no band: the whole held split as a descriptive monitor
        held = load(args.data, "held")
    if not rows:
        raise SystemExit(f"TRAIN_EMPTY_BAND fold {args.fold}: no training rows outside its band")
    model = ParamPredictor()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen = torch.Generator().manual_seed(0)
    every, losses, curve = log_every(args.steps), [], []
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
        if step % every == 0 or step == args.steps:
            ls, lc = ls.detach(), lc.detach()
            log = {"step": step, "train_l1": float(np.mean(losses[-every:])),
                   "sigma255": float(ls.exp().mean()), "c": float(lc.exp().mean())}  # fmt: skip
            if held:
                hs, hc = predict(model, held)
                log["held_l1"] = float(interp_table(stack(held, "table_l1"), hs, hc).mean())
            print("LOG", json.dumps(log), flush=True)
            curve.append(log)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / "predictor.pt")
    params = sum(p.numel() for p in model.parameters())
    gap = overfit(curve, "train_l1", "held_l1", args.steps)
    print("OVERFIT_GAP", str(gap).lower(), flush=True)
    rec = {"fold": args.fold, "params": params, "overfit_gap": gap, "log": curve}
    (args.out / "predictor_log.json").write_text(json.dumps(rec, indent=1))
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


def clamp_point(ls, lc):
    """(log σ, log c) → (σ ×1/255, c) inside the grid range (c ≤ 1: restore_pnp's weight)."""
    sig = min(max(math.exp(float(ls)), GRID_SIGMA[0]), GRID_SIGMA[-1])
    return sig, min(max(math.exp(float(lc)), GRID_C[0]), GRID_C[-1])


def score_restore_pnp(rows, ps, pc, fixed, ctx, op_fn=None):
    """Gate scoring (auditor, 27 Oct): each held row's crop rebuilt (s30_table.crop_case, at its
    stored box) and restored by s30_table.node, the restore_pnp path, never the shared solve, at the
    predicted (σ, c) and at the fixed (log σ, log c). `op_fn(case, p)` swaps H for H′. Returns PSNR
    arrays (pred, fixed), via clamp_point."""
    import s30_table as tab

    pred, base = [], []
    for r, ls, lc in zip(rows, ps.tolist(), pc.tolist(), strict=True):
        got = tab.crop_case(r["case"], r["draw"], *ctx, op_fn=op_fn, box=r["box"])
        assert got is not None, (r["case"], r["draw"])
        yc, cop, cs, sc, sigma_n, s0, _ = got
        s0 = None if tuple(r["box"]) == (0, 0, *tab.SHAPE) else s0  # full rows: dpir exactly
        for out, (s, c) in ((pred, clamp_point(ls, lc)), (base, clamp_point(*fixed))):
            x = tab.node(yc, cop, cs, ctx[0], sigma_n, s, c, s0)
            out.append(tab.gyroblur_metrics(x.cpu(), sc)["psnr_db"])
    return np.array(pred), np.array(base)


def context(device):
    """(dru, starts, st, mats, device) for crop_case."""
    import s30_table as tab

    starts, st = tab.stream(tab.ROOT)
    return tab.drunet_on(device), starts, st, tab.rsblur.matrices(), device


def recipe_model(ckpt):
    from gyrorestore.recipe_head import RecipeHead

    model = RecipeHead().eval()
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    return model


def corrections(model, rows):
    """RecipeNet's correction per row, from the row's stored inputs on H (no labels needed)."""
    from gyrorestore.recipe_head import to_correction

    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            part = rows[i : i + 32]
            gyro = torch.stack([torch.as_tensor(r["gyro"]).float() for r in part])
            sigma = torch.tensor([float(r["sigma_n"]) for r in part])
            out += [to_correction(v) for v in model(stack(part, "inputs"), sigma, gyro)]
    return out


def recipe_on_s(rows, ckpt, ctx):
    """§31 gate 1 on H′ (auditor Q3): op_fn(case, p) builds H′ from RecipeNet's correction, and the
    rows' predictor inputs are recomputed on H′ (the predictor is applied on H′ at inference).
    Returns (op_fn, rows on H′). ponytail: each held frame's e1 solve runs twice (here and in
    crop_case); fine at 200 frames."""
    import r27_refiner as r27
    import s30_table as tab

    from gyrorestore import perturb

    dru, starts, st, mats, device = ctx
    corr = corrections(recipe_model(ckpt), rows)
    by_case = {r["case"]: (r["draw"], c) for r, c in zip(rows, corr, strict=True)}
    assert len(by_case) == len(rows), "one draw per held case"

    def op_fn(case, p):
        draw, corr = by_case[case]
        return r27.operator(case, perturb.corrected(p, corr), starts, st, draw, device)

    moved = []
    for r in rows:
        f = tab.frame_case(r["case"], r["draw"], *ctx, op_fn=op_fn)
        moved.append(r | {"inputs": tab.inputs_of(f), "sigma_n": f.sigma_n})
    return op_fn, moved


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
    ctx, op_fn = context(args.device), None
    if args.recipe:  # §31: RecipeNet passed gate R, so gate 1 is scored on H′
        op_fn, held_on = recipe_on_s(held, args.recipe, ctx)
    ps, pc = predict(model, held_on if args.recipe else held)
    pred, base, own = at(psnr, ps.double(), pc.double()), at(psnr, fs, fc), at(psnr, os_, oc)
    oracle = psnr.flatten(1).max(1).values
    table_gain = (pred - base).numpy()  # descriptive only
    exact_pred, exact_base = score_restore_pnp(held, ps, pc, (fs, fc), ctx, op_fn)
    gain = exact_pred - exact_base  # the pre-registered decision (restore_pnp)
    cases = [r["case"] for r in held]
    own_gap = float((own - base).mean())
    rec = {
        "fold": args.fold,
        "fixed_train_band": {"sigma255": math.exp(fs), "c": math.exp(fc)},
        "fixed_held_band_in_sample": {"sigma255": math.exp(os_), "c": math.exp(oc)},
        "scoring": "restore_pnp at the predicted and fold-fitted fixed points (option A)",
        "operator": "H′ (RecipeNet " + str(args.recipe) + ")" if args.recipe else "H",
        "gain_psnr": bootstrap(gain, cases),
        "table_gain_psnr_descriptive": bootstrap(table_gain, cases),
        "gain_l1": float((at(l1, ps.double(), pc.double()) - at(l1, fs, fc)).mean()),
        "own_fixed_gap_db": own_gap,
        "share_of_own_gap_closed": float(table_gain.mean() / own_gap) if own_gap else None,
        "oracle_gap_db": float((oracle - base).mean()),
        "share_of_oracle_gap_closed": float(table_gain.mean() / float((oracle - base).mean())),
        "gate_unpassable": gate_unpassable(own_gap),
        "pred_sigma255_mean": float(ps.exp().mean()),
        "pred_c_mean": float(pc.exp().mean()),
        "clamp_share": clamp_share(ps, pc),
        "share_c_below_0.05": float((pc.exp() < 0.05).double().mean()),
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


def v1_corrected(corr):
    """op_fn(frame) for v1_case: the A2 operator (t_d +5 ms, A2 pose count) after the correction."""
    from v1_t1 import CENTRE_MS, operator_at

    def op_fn(frame):
        operator_at(frame, CENTRE_MS)  # sets the frame's A2 pose count
        phi = torch.zeros(7, dtype=torch.float64)
        phi[0] = CENTRE_MS / 1000
        return frame.corrected_operator(corr, phi, pivot_scale=frame.shape[1] / 1280)

    return op_fn


def gate1c(args):
    """V1 cal frames 9–20 (dev, range-informed): predictor vs the best fixed point fitted on ALL S
    train tables; restore_pnp 1-stage on the A2 operator (or H′ via a later hook); paired frame
    bootstrap of the PSNR gain, pass iff CI low > 0."""
    import s30_v1_inputs as v1

    rows, picks = load(args.v1, "v1cal", tags=("",)), v1.picks()[: args.limit]
    fs, fc = fixed_point(stack(load(args.data, "train"), "table_l1"))
    model = ParamPredictor()
    model.load_state_dict(torch.load(args.ckpt, weights_only=True))
    device = torch.device(args.device)
    dru = context(device)[0]
    by_case = {r["case"]: r for r in rows}
    ops, cases = {}, {}
    if args.recipe:  # §31: H′ from RecipeNet's correction on the frame's stored inputs (on A2)
        for r, corr in zip(rows, corrections(recipe_model(args.recipe), rows), strict=True):
            ops[r["case"]] = v1_corrected(corr)
    for pick in picks:
        name = f"{pick['video']}:{pick['index']}"
        cases[name] = v1.v1_case(pick, args.root, dru, device, ops.get(name))
        if args.recipe:  # predictor inputs on H′
            c = cases[name]
            by_case[name] = by_case[name] | {"inputs": v1.tab.inputs_of(c), "sigma_n": c.sigma_n}
    rows = [by_case[r["case"]] for r in rows]
    ps, pc = predict(model, rows)
    pred, base = [], []
    for pick in picks:
        r = by_case[f"{pick['video']}:{pick['index']}"]
        i = rows.index(r)
        case = cases[r["case"]]
        pred.append(v1.restore(case, dru, *clamp_point(ps[i], pc[i])))
        base.append(v1.restore(case, dru, *clamp_point(fs, fc)))
    gain = np.array(pred) - np.array(base)
    rec = {
        "label": "dev, range-informed (frames 9-20 informed A2 and the t_d range)",
        "scoring": "restore_pnp 1-stage (gamma_wrap.dpir), V1 PSNR on sRGB bytes",
        "operator": "H′ (RecipeNet " + str(args.recipe) + ")" if args.recipe else "A2",
        "fixed_all_s_train": {"sigma255": math.exp(fs), "c": math.exp(fc)},
        "gain_psnr": bootstrap(gain, list(range(len(gain)))),
        "pred_sigma255": ps.exp().tolist(),
        "pred_c": pc.exp().tolist(),
        "share_c_below_0.05": float((pc.exp() < 0.05).double().mean()),
        "clamp_share": clamp_share(ps, pc),
    }
    rec["pass"] = rec["gain_psnr"]["ci95"][0] > 0
    print("GATE1C", json.dumps(rec), flush=True)
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "fixed", "gate1", "gate1c"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--fold", choices=tuple(BANDS), required=name != "gate1c", default="none")
    t = sub.choices["train"]
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--batch", type=int, default=32)
    for name in ("gate1", "gate1c"):
        g = sub.choices[name]
        g.add_argument("--ckpt", type=Path, required=True)
        g.add_argument("--record", type=Path)
        g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        g.add_argument("--recipe", type=Path, help="§31: RecipeNet ckpt (R passed): score on H′")
    sub.choices["gate1c"].add_argument("--v1", type=Path, required=True, help="v1cal_*.pt dir")
    sub.choices["gate1c"].add_argument("--root", type=Path, required=True, help="V1 cal root")
    sub.choices["gate1c"].add_argument("--limit", type=int, default=None, help="smoke: frames")
    args = parser.parse_args()
    {"train": train, "fixed": fixed, "gate1": gate1, "gate1c": gate1c}[args.cmd](args)


if __name__ == "__main__":
    main()
