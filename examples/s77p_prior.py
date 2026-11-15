#!/usr/bin/env python3
"""019 §77p: a learned prior inside the exact-H chain (pool, eval, stats; training is the
Lightning config gyrorestore.training.configs.s77p.prior).

  pool   TRAIN ids outside every s_dev_split gyro segment holding a B1b case, > 200 from every
         B1b case (the scene-leak guard, above §33's same-scene gap of 184; amendment P1:
         group-span bands left no ids) and dHash > 10 bits from every B1b frame; 8 val ids by
         the same rule, the highest ids in distinct segments (amendment P2); training then also
         kept out of the val segments, > 200 and dHash > 10 away from every val id.
         One 256² crop per id: the centre of E1's crop_box; cached to POOL/<case>.pt.
  eval   the 51 §77o-b crops with §77o-b's inputs re-derived (Y, y2f, hx_filled, + 0.005 noise):
         trained model P*, its untrained init I* at the training CG budget, and the init with
         converged CG (I0x, a reproduction check against current8's O0 row); GyroDeblurNet on Y
         is re-run as the input-reproduction check against the §77o-b row.
  stats  vs GyroDeblurNet with §77o-b's joint anchor; decision rule of the pre-registration.

    python examples/s77p_prior.py pool --out POOL
    python examples/s77p_prior.py eval --ckpt CKPT --out DIR --device mps [--limit N]
    python examples/s77p_prior.py stats --out DIR --metrics RUN/logs/version_0/metrics.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s77_e1 import psnr, save  # noqa: E402
from s77o_oracle import render  # noqa: E402

BENCH = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
GUARD, DHASH_MIN, N_TRAIN, N_VAL, SEED, CROP = 200, 10, 400, 8, 7700, 256
ARMS = ("P0", "P2", "Pc", "Pg", "I0", "I2", "I0x")


def bands(cases):
    """[lo, hi] id bands: each case ± GUARD."""
    return [(c - GUARD, c + GUARD) for c in cases]


def select(ids, excluded_bands, excluded_hashes, dhash, rng, seg=None, held_segs=()):
    """ids outside every held segment and band, > DHASH_MIN bits from every excluded hash (a
    per-frame filter, never transitive), in seeded order; `counts` tallies each rejection."""

    def ok(c):
        if seg is not None and seg[c] in held_segs:
            counts["segment"] += 1
            return False
        if any(lo <= c <= hi for lo, hi in excluded_bands):
            counts["band"] += 1
            return False
        if min((int((h != dhash(c)).sum()) for h in excluded_hashes), default=64) <= DHASH_MIN:
            counts["dhash"] += 1
            return False
        return True

    counts = {"segment": 0, "band": 0, "dhash": 0}
    order = ids if rng is None else rng.permutation(ids)  # rng None: the given order
    return counts, (int(c) for c in order if ok(int(c)))  # lazy: dhash reads a PNG


def pool(args):
    import s72_b1b as b1b
    from s72_select import dhash
    from s77_e1 import SSD_ROOT, crop_box, geometry, split_stream
    from s_dev_split import segments

    from gyrorestore import hprime
    from gyrorestore.operator import MotionBlur

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    crops = json.loads(b1b.CROPS.read_text())["crops"]  # all 60 (51 eval + 9 B1B_SEEN)
    cases = [c["case"] for c in crops]
    stream = split_stream(SSD_ROOT, "train")
    starts = stream[0]
    label, _ = segments(starts)
    seg = {i: label[starts[i - 1]] for i in range(1, 5501)}
    held, held_hash, held_segs = bands(cases), [dhash(c) for c in cases], {seg[c] for c in cases}
    rng = np.random.default_rng(SEED)
    val, train = [], []
    # P2: val packed at the top of the id range (descending), so its ±200 bands cost one region
    top_down = np.arange(5500, 0, -1)
    vcounts, pick = select(top_down, held, held_hash, dhash, None, seg, held_segs)
    for c in pick:
        if all(seg[c] != seg[v] for v in val) and crop_box(c, stream):
            val.append(c)
        if len(val) == N_VAL:
            break
    held_segs |= {seg[v] for v in val}
    hashes = held_hash + [dhash(v) for v in val]
    ids = np.arange(1, 5501)
    tcounts, pick = select(ids, held + bands(val), hashes, dhash, rng, seg, held_segs)
    no_box = 0
    for c in pick:
        if crop_box(c, stream):
            train.append(c)
        else:
            no_box += 1
        if len(train) == N_TRAIN:
            break
    feasibility = dict(val_rejected=vcounts, train_rejected=dict(tcounts, no_crop_box=no_box),
                       n_val=len(val), n_train=len(train))  # fmt: skip
    print("FEASIBILITY", json.dumps(feasibility), flush=True)
    # auditor P1: if fewer than N_TRAIN remain, take them all (never relax the guard)
    assert len(val) == N_VAL and train, feasibility
    assert not set(val) & set(train) and not set(cases) & set(train + val)
    for case in val + train:
        path = out / f"{case:06d}.pt"
        if path.exists():
            continue
        top, left = crop_box(case, stream)
        box = (top + (384 - CROP) // 2, left + (384 - CROP) // 2)
        h, w = hprime.poses(geometry(case, box, stream))
        op = MotionBlur(h.double(), w.double(), (CROP, CROP), cache_entries=0)
        x, blur, sat = (b1b.crop(b1b.load(n, case), *box)[:, :CROP, :CROP]
                        for n in ("sharp", "avg_blur", "sat_mask"))  # fmt: skip
        rec = dict(x=x, blur=blur, sat=sat, hx=op.forward(x.double()).float(), support=op.mask,
                   h=h.double(), w=w.double(), case=case, box=list(box))  # fmt: skip
        torch.save(rec, path)
        print("POOL", case, flush=True)
    save(dict(train=train, val=val, held_bands=held, val_bands=bands(val), seed=SEED, crop=CROP,
              held_segments=sorted(int(v) for v in held_segs), feasibility=feasibility,
              rule=__doc__.split("  eval")[0].strip()), out / "manifest.json")  # fmt: skip


def one(item, dev, model, gdn, stream, mats, old):
    from dataclasses import replace

    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s72_b1b import crop, load
    from s_fair_eval import light_y

    from gyrorestore import gyrodeblur, hprime, rsblur
    from gyrorestore.benchmark import K
    from gyrorestore.operator import MotionBlur
    from gyrorestore.perturb import Perturbation
    from gyrorestore.pnp import blind_sigma

    case, top, left = item["case"], item["top"], item["left"]
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
    support = op.mask.cpu()
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    hx = MotionBlur(h.double(), w.double(), (384, 384), cache_entries=0).forward(x.double())
    hxf = torch.where(support, hx.float(), blur)
    draw = rsblur.sample(np.random.default_rng(case))
    y, _ = render(blur, sat, draw, mats, seed=case + 1)
    y2f, _ = render(hxf, torch.zeros_like(sat), draw, mats, seed=case + 1)
    n005 = torch.randn(hx.shape, generator=torch.Generator().manual_seed(case)) * 0.005
    obs = {"0": y, "2": y2f, "c": hxf, "g": hxf + n005}
    scope = masks(x, support)["score"]

    def run(o, trained, converged=False):
        mask = support & ~torch.from_numpy(light_y(o.permute(1, 2, 0)))
        sigma = max(blind_sigma(o.permute(1, 2, 0).numpy(), mask.numpy()), 0.005)
        m = model[trained]
        steps, rtol = m.cg_steps, m.rtol
        if converged:
            m.cg_steps, m.rtol, m.early_stop = 1500, 1e-6, True
        try:
            img, conv = m(o.to(dev), sigma, op, mask[None].expand_as(o).float().to(dev))
        finally:
            m.cg_steps, m.rtol, m.early_stop = steps, rtol, False
        return img.cpu(), dict(sigma=sigma, unconverged=sum(not c for c in conv))

    t0, out = time.time(), {}
    with torch.no_grad():
        for k in ("0", "2", "c", "g"):
            out[f"P{k}"] = run(obs[k], "trained")
        for k in ("0", "2"):
            out[f"I{k}"] = run(obs[k], "init")
        out["I0x"] = run(y, "init", converged=True)
        gd = gyrodeblur.predict(gdn, y.to(dev), gdn_field(op, (384, 384)).to(dev)).cpu()
    row = dict(case=case, group=item["group"], box=[top, left])
    for arm in ARMS:
        img, info = out[arm]
        row[arm] = dict(disp=psnr(img, x, scope, True), lin=psnr(img, x, scope, False), **info)
    row["gdn_repro"] = psnr(gd, x, scope, True) - old[case]["gdn"]["disp"]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def evaluate(args):
    import s72_b1b as b1b
    from ml_collections import ConfigDict
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, split_stream

    from gyrorestore import gyrodeblur, rsblur
    from gyrorestore.training.configs.s77p.prior import get_config
    from gyrorestore.training.lightning_modules.unrolled_module import build_model

    torch.manual_seed(0)
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg: ConfigDict = get_config().model
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    trained = build_model(cfg, dev)
    trained.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    model = {"trained": trained.eval(), "init": build_model(cfg, dev).eval()}
    gdn = gyrodeblur.load_network(b1b.GDN, device=args.device)
    old = {json.loads(r)["case"]: json.loads(r)
           for r in (BENCH / "s77ob-oracle/rows.jsonl").read_text().splitlines()}  # fmt: skip
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    path = out / "rows.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(r)["case"] for r in path.read_text().splitlines()}
    todo = [c for c in crops if c["case"] not in done][: args.limit]
    with open(path, "a") as fh:
        for item in todo:
            row = one(item, dev, model, gdn, stream, mats, old)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("DONE", item["case"], row["seconds"], flush=True)
    print("RUN_COMPLETE", len(done) + len(todo), "of", len(crops))


def plateau(metrics):
    """val/psnr per validation: last 25 % of the run vs its start (pre-registered < 0.1 dB)."""
    import csv

    pts = [(int(r["step"]), float(r["val/psnr"])) for r in csv.DictReader(open(metrics))
           if r.get("val/psnr")]  # fmt: skip
    last = max(s for s, _ in pts)
    tail = [v for s, v in pts if s >= 0.75 * last]
    change = float(tail[-1] - tail[0])
    return dict(curve=pts, tail_change=change, plateaued=abs(change) < 0.1)


def stats(args):
    from s_fair_eval import cluster_bootstrap

    out = Path(args.out)
    rows = [json.loads(r) for r in (out / "rows.jsonl").read_text().splitlines()]
    ob = {json.loads(r)["case"]: json.loads(r)
          for r in (BENCH / "s77ob-oracle/rows.jsonl").read_text().splitlines()}  # fmt: skip
    o = {json.loads(r)["case"]: json.loads(r)
         for r in (BENCH / "s77o-oracle/rows.jsonl").read_text().splitlines()}  # fmt: skip
    for r in rows:  # §77o-b's arms on the same crops and inputs
        r.update({k: v for k, v in ob[r["case"]].items() if isinstance(v, dict)})
    groups = np.array([r["group"] for r in rows])
    blocks = json.loads((BENCH / "s77-e1-prep/blocks.json").read_text())["blocks"]
    e1rows = [json.loads(line) for p in sorted((BENCH / "s77-e1/all").glob("rows_*.jsonl"))
              for line in p.read_text().splitlines()]  # fmt: skip
    e1d = np.array([x["pg"]["ours"]["disp"] - x["pg"]["gdn_exact"]["disp"] for x in e1rows])
    e1cl = np.array([blocks[str(x["id"])] for x in e1rows])
    rng = np.random.default_rng(0)
    gk, bk = sorted(set(groups.tolist())), sorted(set(e1cl.tolist()))
    g_idx = [np.flatnonzero(groups == k) for k in gk]
    b_idx = [np.flatnonzero(e1cl == k) for k in bk]
    picks = [(np.concatenate([g_idx[i] for i in rng.choice(len(gk), len(gk))]),
              np.concatenate([b_idx[i] for i in rng.choice(len(bk), len(bk))]))
             for _ in range(10_000)]  # fmt: skip
    anchor = np.array([e1d[b].mean() for _, b in picks])
    d = lambda a, b: np.array([r[a]["disp"] - r[b]["disp"] for r in rows])  # noqa: E731

    def plain(v):
        by = {k: v[groups == k].mean() for k in gk}
        return dict(mean=float(v.mean()), median=float(np.median(v)),
                    ci=cluster_bootstrap(v.tolist(), groups.tolist()), wins=int((v > 0).sum()),
                    group_wins=int(sum(m > 0 for m in by.values())))  # fmt: skip

    def joint(v):
        boot = np.array([v[g].mean() for g, _ in picks]) + anchor
        return dict(mean=float(v.mean() + e1d.mean()), ci=np.percentile(boot, [2.5, 97.5]).tolist())

    seen = np.array([o[r["case"]]["O2"]["disp"] - o[r["case"]]["gdn_O2"]["disp"] for r in rows])
    res = dict(n=len(rows), groups=len(gk), e1_pg=float(e1d.mean()))
    res["mean_disp"] = {a: float(np.mean([r[a]["disp"] for r in rows])) for a in ARMS}
    for arm in ("P0", "P2", "O0", "O2f", "O3f"):
        res[f"{arm}_minus_gdn"] = plain(d(arm, "gdn"))
        res[f"{arm}_corr"] = joint(d(arm, "gdn") - seen)
    for a, b in (("P0", "O0"), ("P2", "O2f"), ("P2", "O3f"), ("P2", "Oaf"), ("Pc", "Ocf"),
                 ("Pc", "gdn_none_filled"), ("Pg", "gdn_g005_filled"), ("Pg", "g005_filled"),
                 ("P0", "I0"), ("P2", "I2"), ("I0", "O0"), ("I0x", "O0"), ("I0", "I0x"),
                 ("P2", "P0")):  # fmt: skip
        res[f"{a}_minus_{b}"] = plain(d(a, b))
    res["guard_clean"] = dict(Pc_minus_Ocf=res["Pc_minus_Ocf"]["mean"],
                              ok=res["Pc_minus_Ocf"]["mean"] >= -0.5)  # fmt: skip
    res["repro"] = dict(gdn_max_abs_db=float(max(abs(r["gdn_repro"]) for r in rows)),
                        I0x_minus_O0=res["I0x_minus_O0"]["mean"])  # fmt: skip
    res["unconverged"] = {a: sum(r[a].get("unconverged", 0) for r in rows) for a in ARMS}
    res["plateau"] = plateau(args.metrics) if args.metrics else None
    p0, p2 = res["P0_corr"], res["P2_corr"]
    if p0["ci"][0] > 0:
        verdict = "GO: scale on GPU (quote) and blind R20 vs GDN"
    elif p2["ci"][1] < 0:
        verdict = "STOP-signal, provisional (narrow val)" + (
            "" if res["plateau"] and res["plateau"]["plateaued"] else "; val not plateaued"
        )  # auditor, P2: val is one id stretch, so a STOP stays provisional regardless
    elif p2["ci"][0] > 0:
        verdict = "between: P2 wins, P0 does not; repair is the target, bounded by P2 − P0"
    else:
        verdict = "inconclusive"
    res["decision"] = verdict
    save(res, out / "claims.json")
    print(json.dumps({k: v for k, v in res.items() if k != "plateau"}, indent=1))
    if res["plateau"]:
        print("plateau", res["plateau"]["tail_change"], res["plateau"]["plateaued"])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["pool", "eval", "stats"])
    a.add_argument("--out", required=True)
    a.add_argument("--ckpt")
    a.add_argument("--metrics")
    a.add_argument("--device", default="cpu")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    {"pool": pool, "eval": evaluate, "stats": stats}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
