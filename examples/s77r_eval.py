#!/usr/bin/env python3
"""019 §77r evaluation (reports/s77r-robust-preregistration.md).

synth    the 51 §77o-b crops at 384²: the robust model R at the exact H on Y / y2f / H x filled
         (R0, R2, Rc), and on Y at one fixed perturbed H′ per crop (Rp), with the §77p model (Pp)
         and GyroDeblurNet (gdn_p, its field from H′) on the same Y and H′. Head stats per arm.
stats    synthetic contrasts (group bootstrap; R0/R2 corrected with §77p's joint anchor), the guard
         Rc − Pc, the collapse and bound-pinning checks, and the perturbation exposure (train/val).
r20      R (own σ) and P0b (§77p at blind σ, as trained) on the 20 R20 scenes (§70 inputs).
gallery  the three-way R / P0b / GDN (+4 catch) and the two-way P0b / current8 (+6 catch pairs),
         each with its own sealed key.

    python examples/s77r_eval.py synth --out DIR [--device mps]
    python examples/s77r_eval.py stats --out DIR
    python examples/s77r_eval.py r20 --out DIR [--device mps]
    python examples/s77r_eval.py gallery --out DIR --page DIR
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from s77_e1 import psnr, save  # noqa: E402
from s77o_oracle import render  # noqa: E402

BENCH = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
P_CKPT = Path.home() / "thesis/weights/s77p-prior/pilot/checkpoints/best-step=001400.ckpt"
R_DIR = Path.home() / "thesis/weights/s77r-robust/pilot"
FRAME = (720, 1280)
SYNTH = ("R0", "R2", "Rc", "Rp", "Pp", "gdn_p")
THREE = ("r", "p0b", "gdn_cached")
N_CATCH3, N_CATCH2 = 4, 6


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def models(dev):
    from gyrorestore.training.configs.s77r.robust import get_config
    from gyrorestore.training.lightning_modules.unrolled_module import build_model

    cfg = get_config().model
    out = {}
    best = sorted((R_DIR / "checkpoints").glob("best-*.ckpt"))
    for name, path, robust in (("R", best[-1], True), ("P", P_CKPT, False)):
        cfg.robust = robust
        m = build_model(cfg, dev)
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        m.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        out[name] = m.to(dev).eval()  # build_model places only the prior; the head too
        print("MODEL", name, path.name, sha256(path)[:12], flush=True)
    return out


def blind(y, support):
    from s_fair_eval import light_y

    from gyrorestore.pnp import blind_sigma

    mask = support & ~torch.from_numpy(light_y(y.permute(1, 2, 0)))
    return mask, max(blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy()), 0.005)


def apply(model, y, op, support, dev):
    mask, sigma = blind(y, support)
    model.stats = {}
    with torch.no_grad():
        img, conv = model(y.to(dev), sigma, op, mask[None].expand_as(y).float().to(dev))
    return img.cpu(), dict(sigma=sigma, unconverged=sum(not c for c in conv), **model.stats)


def eval_perturbation(case):
    from gyrorestore import perturb

    p = perturb.sample(random.Random(f"s77r-eval-{case}"), FRAME[1], FRAME[0], clean=False,
                       dr=True)  # fmt: skip
    return replace(p, obj={})


def one(item, dev, m, gdn, stream, mats):
    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s72_b1b import crop, load

    from gyrorestore import gyrodeblur, hprime, rsblur
    from gyrorestore.benchmark import K
    from gyrorestore.operator import MotionBlur
    from gyrorestore.perturb import Perturbation

    case, top, left = item["case"], item["top"], item["left"]
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
    support = op.mask.cpu()
    p = eval_perturbation(case)
    hp, wp = hprime.poses(hprime.geometry(case, 0, p, (top, left), 81, *stream, K))
    op_p = MotionBlur(hp.float().to(dev), wp.float().to(dev), (384, 384), cache_entries=50_000_000)
    support_p = support & op_p.mask.cpu()
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    hx = MotionBlur(h.double(), w.double(), (384, 384), cache_entries=0).forward(x.double())
    hxf = torch.where(support, hx.float(), blur)
    draw = rsblur.sample(np.random.default_rng(case))
    y, _ = render(blur, sat, draw, mats, seed=case + 1)
    y2f, _ = render(hxf, torch.zeros_like(sat), draw, mats, seed=case + 1)
    scope = masks(x, support)["score"]
    t0, out = time.time(), {}
    out["R0"] = apply(m["R"], y, op, support, dev)
    out["R2"] = apply(m["R"], y2f, op, support, dev)
    out["Rc"] = apply(m["R"], hxf, op, support, dev)
    out["Rp"] = apply(m["R"], y, op_p, support_p, dev)
    out["Pp"] = apply(m["P"], y, op_p, support_p, dev)
    with torch.no_grad():
        field = gdn_field(op_p, (384, 384)).to(dev)
        out["gdn_p"] = (gyrodeblur.predict(gdn, y.to(dev), field).cpu(), {})
    pert = dict(t_d=p.t_d, ois=p.ois, bias=list(p.bias), dr=list(p.dr))
    row = dict(case=case, group=item["group"], box=[top, left], perturbation=pert)
    for arm in SYNTH:
        img, info = out[arm]
        row[arm] = dict(disp=psnr(img, x, scope, True), lin=psnr(img, x, scope, False), **info)
    row["seconds"] = round(time.time() - t0, 1)
    return row


def do_synth(args):
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, split_stream

    from gyrorestore import gyrodeblur, rsblur

    torch.manual_seed(0)
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = models(dev)
    gdn = gyrodeblur.load_network(b1b.GDN, device=args.device)
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    path = out / "rows.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(r)["case"] for r in path.read_text().splitlines()}
    with open(path, "a") as fh:
        for item in [c for c in crops if c["case"] not in done][: args.limit]:
            row = one(item, dev, m, gdn, stream, mats)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("DONE", item["case"], row["seconds"], flush=True)
    print("SYNTH_COMPLETE", flush=True)


def exposure(params, fixed):
    """Perturbation exposure, replayed exactly from ExactHCrops' seeded steps (kind, observation,
    then the perturbed draw): one draw per case if fixed (val), else draws 0–4 per case (train:
    2000 loads over 400 cases, ~5 each; the loader's order decides the exact count)."""
    from gyrorestore import perturb
    from gyrorestore.training.datasets.exact_h import ExactHCrops, observe

    ds = ExactHCrops(**params)
    kinds, t_d, ois = {"exact": 0, "clean": 0, "perturbed": 0}, [], []
    for case in ds.cases:
        rec = torch.load(ds.pool / f"{case:06d}.pt", weights_only=True)
        for draw in [0] if fixed else range(5):
            rng = np.random.default_rng([ds.seed, case, draw])
            kind = "consistent" if rng.random() < ds.share else "dataset"
            observe(rec, kind, rng, ds.mats)
            if not rng.random() < ds.perturbed:
                kinds["exact"] += 1
                continue
            p = perturb.sample(random.Random(f"s77r-{ds.seed}-{case}-{draw}"), FRAME[1], FRAME[0],
                               dr=True)  # fmt: skip
            if p == perturb.Perturbation():
                kinds["clean"] += 1
                continue
            kinds["perturbed"] += 1
            t_d.append(abs(p.t_d) * 1e3)
            ois.append(p.ois)
    q = lambda v: np.percentile(v, [10, 50, 90]).round(3).tolist() if v else None  # noqa: E731
    return dict(kinds=kinds, abs_t_d_ms_q=q(t_d), ois_q=q(ois),
                ois_below_1=float(np.mean(np.array(ois) < 1)) if ois else None)  # fmt: skip


def do_stats(args):
    from s_fair_eval import cluster_bootstrap

    out = Path(args.out)
    rows = [json.loads(r) for r in (out / "rows.jsonl").read_text().splitlines()]
    pe = {json.loads(r)["case"]: json.loads(r)
          for r in (BENCH / "s77p-prior/eval/rows.jsonl").read_text().splitlines()}  # fmt: skip
    ob = {json.loads(r)["case"]: json.loads(r)
          for r in (BENCH / "s77ob-oracle/rows.jsonl").read_text().splitlines()}  # fmt: skip
    o = {json.loads(r)["case"]: json.loads(r)
         for r in (BENCH / "s77o-oracle/rows.jsonl").read_text().splitlines()}  # fmt: skip
    for r in rows:
        r.update({k: v for k, v in pe[r["case"]].items() if k in ("P0", "P2", "Pc")})
        r["gdn"] = ob[r["case"]]["gdn"]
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
    res = dict(n=len(rows), groups=len(gk))
    res["mean_disp"] = {a: float(np.mean([r[a]["disp"] for r in rows]))
                        for a in (*SYNTH, "P0", "P2", "Pc", "gdn")}  # fmt: skip
    for arm in ("R0", "R2", "P0", "P2"):
        res[f"{arm}_corr"] = joint(d(arm, "gdn") - seen)
    for a, b in (("Rc", "Pc"), ("R0", "P0"), ("R2", "P2"), ("Rp", "Pp"), ("Rp", "gdn_p"),
                 ("Pp", "gdn_p"), ("R0", "Rp"), ("P0", "Pp")):  # fmt: skip
        res[f"{a}_minus_{b}"] = plain(d(a, b))
    res["guard_clean"] = dict(Rc_minus_Pc=res["Rc_minus_Pc"]["mean"],
                              ok=res["Rc_minus_Pc"]["mean"] >= -0.5)  # fmt: skip
    head = {}
    for arm in ("R0", "R2", "Rc", "Rp"):
        a = np.log([r[arm]["sigma_factor"] for r in rows])
        k = np.array([r[arm]["k"] for r in rows])
        head[arm] = dict(
            std_a=float(a.std()), std_log_k=float(np.log(k).std()),
            k_q=np.percentile(k, [10, 50, 90]).round(2).tolist(),
            sigma_factor_q=np.percentile(np.exp(a), [10, 50, 90]).round(3).tolist(),
            w_mean=float(np.mean([r[arm]["w_mean"] for r in rows])),
            w_below_02=float(np.mean([r[arm]["w_below_0.2"] for r in rows])),
            k_at_bound=float(np.mean((k < 1.01) | (k > 99.0))),
            k_at_100=float(np.mean(k > 99.0)),
            a_at_bound=float(np.mean(np.abs(a) > math.log(4) - 1e-3)),
        )  # fmt: skip
    res["head"] = head
    r0 = head["R0"]
    res["collapse"] = r0["std_log_k"] < 0.05 and r0["std_a"] < 0.02
    res["head_inactive"] = r0["k_at_100"] > 0.5
    from gyrorestore.training.configs.s77r.robust import get_config

    cfg = get_config().data
    train = {k: v for k, v in cfg.train.params.items()}
    val = {k: v for k, v in cfg.val.params.items() if k != "fixed"}
    res["exposure"] = dict(train=exposure(train, False), val=exposure(val, True))
    res["unconverged"] = {a: sum(r[a].get("unconverged", 0) for r in rows) for a in SYNTH}
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))


def do_r20(args):
    from r_gyroblur_real import encode
    from s73_g2 import S70

    from gyrorestore.operator import MotionBlur

    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = models(dev)
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"]:
        folder = out / scene
        folder.mkdir(exist_ok=True)
        if (folder / "r.json").exists():
            continue
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        y = d["y"].float()
        op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev),
                        tuple(y.shape[-2:]), cache_entries=160_000_000)  # fmt: skip
        for arm, model in (("r", m["R"]), ("p0b", m["P"])):
            t0 = time.time()
            img, info = apply(model, y, op, d["geometric_support"], dev)
            Image.fromarray(encode(img)).save(folder / f"{arm}.png")
            info["seconds"] = round(time.time() - t0, 1)
            (folder / f"{arm}.json").write_text(json.dumps(info, indent=1) + "\n")
            for f in (f"{arm}.png", f"{arm}.json"):
                Path(f"{folder / f}.sha256").write_text(sha256(folder / f) + "\n")
            print("R20", scene, arm, json.dumps(info), flush=True)
    print("R20_DONE", flush=True)


def strips(page, name, scene, srcs, plan):
    from s73_g2 import S70, ZOOM, zooms

    arrays = [np.asarray(Image.open(S70 / scene / "input.png").convert("RGB"))]
    arrays += [np.asarray(Image.open(s).convert("RGB")) for s in srcs]
    Image.fromarray(np.concatenate([a[::2, ::2] for a in arrays], 1)).save(
        page / "strips" / f"{name}_full.png")  # fmt: skip
    names = [f"{name}_full.png"]
    for j, (zy, zx) in enumerate(zooms(scene, plan)):
        tiles = [np.kron(a[zy : zy + ZOOM, zx : zx + ZOOM], np.ones((2, 2, 1), np.uint8))
                 for a in arrays]  # fmt: skip
        Image.fromarray(np.concatenate(tiles, 1)).save(page / "strips" / f"{name}_z{j}.png")
        names.append(f"{name}_z{j}.png")
    return names


def do_gallery(args):
    from s73_g2 import S70

    out, page = Path(args.out), Path(args.page)
    (page / "strips").mkdir(parents=True, exist_ok=True)
    plan = json.loads((S70 / "plan.json").read_text())

    def src(scene, arm):
        cached = arm in ("gdn_cached", "eight_tight")
        return (S70 if cached else out) / scene / f"{arm}.png"

    keys, pages = {}, {}
    for tag, arms, n_catch, letters in (("T", THREE, N_CATCH3, "ABC"),
                                        ("W", ("p0b", "eight_tight"), N_CATCH2, "XY")):  # fmt: skip
        rng = random.Random(f"s77r-r20-items-{tag}")
        items = [dict(scene=s, arms=None) for s in plan["scenes"]]
        items += [dict(scene=s, arms=[rng.choice(arms)] * len(arms))
                  for s in rng.sample(plan["scenes"], n_catch)]  # fmt: skip
        rng.shuffle(items)
        key, listing = {}, []
        for i, it in enumerate(items, 1):
            name = f"{tag}{i:02d}"
            order = it["arms"] or random.Random(f"s77r-r20-key-{name}").sample(arms, len(arms))
            panels = dict(zip(letters, order, strict=True))
            key[name] = dict(scene=it["scene"], catch=it["arms"] is not None, **panels)
            names = strips(page, name, it["scene"], [src(it["scene"], a) for a in order], plan)
            listing.append(dict(item=name, letters=letters, strips=names))
        keys[tag], pages[tag] = key, listing
    for tag, key in keys.items():
        path = out / f"blind_key_{tag}.json"
        path.write_text(json.dumps(key, indent=1) + "\n")
        Path(f"{path}.sha256").write_text(sha256(path) + "\n")
        print("KEY_SHA256", tag, sha256(path), flush=True)
    (page / "items.json").write_text(json.dumps(pages) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["synth", "stats", "r20", "gallery"])
    a.add_argument("--out", required=True)
    a.add_argument("--page")
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    {"synth": do_synth, "stats": do_stats, "r20": do_r20, "gallery": do_gallery}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
