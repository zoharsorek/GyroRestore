#!/usr/bin/env python3
"""019 §77t: GDN-capacity residual compensator on top of the physics chain
(reports/s77t-hybrid-preregistration.md).

cache    precompute the training/val samples once: ExactHCrops draws (75% perturbed H′) → frozen
         §77p chain x_phys, H′x_phys, mask, support, GDN field of H′; fp16 .pt per sample.
synth    the 51 §77o-b crops at 384², inputs 0 (Y, exact H), p (Y, the §77r eval H′), c (H x
         filled): released GDN, G, E, C, C+DC (one more data-consistency + DRUNet stage on C's
         output, descriptive) and x_phys (§77p); display PSNR and the gyro-echo covariance.
stats    group-bootstrap contrasts per input (E − G, C − G, G − gdn, E/C − gdn, C − phys, CDC − C).
r20      E, C, G on the 20 R20 scenes (§70 inputs; x_phys = §77p at blind σ, field of our H).
gallery  the four-way blind E / C / G / GDN cached (+4 catch), sealed key, index.html.

    python examples/s77t_hybrid.py cache --out DIR [--device mps] [--limit N]
    python examples/s77t_hybrid.py synth --out DIR [--device mps] [--limit N]
    python examples/s77t_hybrid.py stats --out DIR
    python examples/s77t_hybrid.py r20 --out DIR [--device mps]
    python examples/s77t_hybrid.py gallery --out DIR --page DIR
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

P_CKPT = Path.home() / "thesis/weights/s77p-prior/pilot/checkpoints/best-step=001400.ckpt"
H_DIR = Path.home() / "thesis/weights/s77t-hybrid"
GDN = Path.home() / "thesis/weights/gdn_synth_epoch300.pt"
INPUTS = ("0", "p", "c")
SYNTH = ("gdn", "G", "E", "C", "CDC", "phys")
FOUR, N_CATCH, LETTERS = ("E", "C", "G", "gdn_cached"), 4, "ABCD"
DRAWS = {"train": (0, 4), "val": (1, 4)}  # split: (seed, draws per id)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physics(dev):
    from gyrorestore.training.configs.s77p import prior
    from gyrorestore.training.lightning_modules.unrolled_module import build_model

    m = build_model(prior.get_config().model, dev)
    state = torch.load(P_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    m.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    return m.to(dev).eval()


def sample(model, s, dev):
    """x_phys, H′x_phys and the GDN field for one ExactHCrops sample."""
    from s71_phase0 import gdn_field

    from gyrorestore.operator import MotionBlur

    shape = tuple(s["y"].shape[-2:])
    op = MotionBlur(s["h"].float().to(dev), s["w"].float().to(dev), shape,
                    cache_entries=50_000_000)  # fmt: skip
    mask = s["mask"][None].expand_as(s["y"]).float().to(dev)
    with torch.no_grad():
        x, _ = model(s["y"].to(dev), s["sigma"], op, mask)
        hx = op.forward(x)
    return x.cpu(), hx.cpu(), gdn_field(op, shape)


def do_cache(args):
    from gyrorestore.training.configs.s77p import prior
    from gyrorestore.training.datasets.exact_h import ExactHCrops

    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = physics(dev)
    params = prior.get_config().data
    manifest = {"p_ckpt_sha256": sha256(P_CKPT), "splits": {}}
    for split, (seed, draws) in DRAWS.items():
        cases = list(params[split].params.cases)
        ds = ExactHCrops(params[split].params.pool, cases, seed=seed, perturbed_share=0.75)
        names = []
        for i, case in enumerate(cases[: args.limit]):
            for draw in range(draws):
                name = f"{split}_{case:06d}_{draw}.pt"
                names.append(name)
                if (out / name).exists():
                    continue
                t0 = time.time()
                ds.loads[i] = draw  # draw index = load count (ExactHCrops' seeding)
                s = ds[i]
                x_phys, hx, field = sample(model, s, dev)
                half = lambda t: t.half().contiguous()  # noqa: E731
                rec = dict(y=half(s["y"]), x=half(s["x"]), x_phys=half(x_phys), hx_phys=half(hx),
                           field=half(field), mask=s["mask"], support=s["support"],
                           sigma=s["sigma"], perturbed=s["perturbed"],
                           consistent=s["consistent"], case=case, draw=draw)  # fmt: skip
                torch.save(rec, out / name)
                print("CACHE", name, int(s["perturbed"]), round(time.time() - t0, 1), flush=True)
        manifest["splits"][split] = names
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("CACHE_COMPLETE", {k: len(v) for k, v in manifest["splits"].items()}, flush=True)


def sidecar(path):
    path = Path(path)
    Path(f"{path}.sha256").write_text(f"{sha256(path)}  {path.name}\n")  # shasum -c format


def hybrids(dev):
    from gyrorestore.hybrid import Hybrid

    out = {}
    for arm in ("G", "E", "C"):
        path = sorted((H_DIR / arm / "checkpoints").glob("best-*.ckpt"))[-1]
        m = Hybrid(arm)
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        m.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        out[arm] = m.to(dev).eval()
        print("MODEL", arm, path.name, sha256(path)[:12], flush=True)
    return out


def blind(y, support):
    from s_fair_eval import light_y

    from gyrorestore.pnp import blind_sigma

    mask = support & ~torch.from_numpy(light_y(y.permute(1, 2, 0)))
    return mask, max(blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy()), 0.005)


def restore_all(y, op, support, phys, nets, dev, gdn=None, dc=False):
    """Every arm on one input: x_phys (§77p), G, E, C (+ C+DC, released GDN on request)."""
    from s71_phase0 import gdn_field

    from gyrorestore import gyrodeblur
    from gyrorestore.solver import conjugate_gradient

    mask, sigma = blind(y, support)
    m3 = mask[None].expand_as(y).float().to(dev)
    yd = y.to(dev)
    with torch.no_grad():
        xp, _ = phys(yd, sigma, op, m3)
        hx = op.forward(xp)
        field = gdn_field(op, tuple(y.shape[-2:])).to(dev)
        out = {"phys": xp}
        for arm, net in nets.items():
            out[arm] = net(yd[None], field[None], xp[None], hx[None], m3[None, :1])[0]
        if dc:  # one more stage of the frozen chain on C's output, at its last (ρ, σ)
            rho, sig = phys.schedule(sigma)
            r, s = rho[-1].clone(), sig[-1].clone()
            z = out["C"]
            solve = conjugate_gradient(lambda v: op.adjoint(op.forward(v) * m3) + r * v,
                                       op.adjoint(yd * m3) + r * z, initial=z, steps=20,
                                       rtol=1e-5, check=False)  # fmt: skip
            out["CDC"] = phys.denoise(solve.image, s)
        if gdn is not None:
            out["gdn"] = gyrodeblur.predict(gdn, yd, field)
    return {k: v.cpu() for k, v in out.items()}, sigma


def echo_cov(img, ref, homographies, support):
    """§76 gyro-echo statistic, descriptive: the largest unnormalised covariance of the display-
    luminance error with itself at lags L/2…L along the exposure's mean motion direction."""
    from s74_diag import blur_direction

    lum = lambda v: (v.clamp(0, 1) ** (1 / 2.2)).mean(0).double()  # noqa: E731
    e = torch.where(support, lum(img) - lum(ref), torch.zeros((), dtype=torch.float64))
    direction, length = blur_direction(homographies, tuple(support.shape))
    best = 0.0
    for lag in range(max(1, int(length / 2)), max(2, int(length) + 1)):
        dx, dy = (direction * lag).round().long().tolist()
        h, w = e.shape
        a = e[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)]
        b = e[max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)]
        best = max(best, float((a * b).mean()))
    return best


def one_synth(item, dev, phys, nets, gdn, stream, mats):
    from dataclasses import replace

    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s72_b1b import crop, load
    from s77_e1 import psnr
    from s77o_oracle import render
    from s77r_eval import eval_perturbation

    from gyrorestore import hprime, rsblur
    from gyrorestore.benchmark import K
    from gyrorestore.operator import MotionBlur
    from gyrorestore.perturb import Perturbation

    case, top, left = item["case"], item["top"], item["left"]
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
    support = op.mask.cpu()
    hp, wp = hprime.poses(hprime.geometry(case, 0, eval_perturbation(case), (top, left), 81,
                                          *stream, K))  # fmt: skip
    op_p = MotionBlur(hp.float().to(dev), wp.float().to(dev), (384, 384), cache_entries=50_000_000)
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    hx = MotionBlur(h.double(), w.double(), (384, 384), cache_entries=0).forward(x.double())
    hxf = torch.where(support, hx.float(), blur)
    y, _ = render(blur, sat, rsblur.sample(np.random.default_rng(case)), mats, seed=case + 1)
    scope = masks(x, support)["score"]
    row, t0 = dict(case=case, group=item["group"]), time.time()
    row["p_fieldmax"] = float(gdn_field(op_p, (384, 384)).abs().max())  # auditor T-D1 split
    for name, yin, o, sup in (("0", y, op, support), ("p", y, op_p, support & op_p.mask.cpu()),
                              ("c", hxf, op, support)):  # fmt: skip
        outs, sigma = restore_all(yin, o, sup, phys, nets, dev, gdn, dc=True)
        row[name] = {a: dict(disp=psnr(v, x, scope, True),
                             echo=echo_cov(v, x, op.homographies, support))
                     for a, v in outs.items()}  # fmt: skip
        row[name]["sigma"] = sigma
    row["seconds"] = round(time.time() - t0, 1)
    return row


def do_synth(args):
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, split_stream

    from gyrorestore import gyrodeblur, rsblur

    torch.manual_seed(0)
    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    phys, nets = physics(dev), hybrids(dev)
    gdn = gyrodeblur.load_network(b1b.GDN, device=args.device)
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    path = out / "rows.jsonl"
    done = (
        {json.loads(r)["case"] for r in path.read_text().splitlines()} if path.exists() else set()
    )
    with open(path, "a") as fh:
        for item in [c for c in crops if c["case"] not in done][: args.limit]:
            row = one_synth(item, dev, phys, nets, gdn, stream, mats)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("DONE", item["case"], row["seconds"], flush=True)
    sidecar(path)
    print("SYNTH_COMPLETE", flush=True)


def do_stats(args):
    from s77_e1 import save
    from s_fair_eval import cluster_bootstrap

    out = Path(args.out)
    rows = [json.loads(r) for r in (out / "rows.jsonl").read_text().splitlines()]
    groups = [r["group"] for r in rows]
    gk = sorted(set(groups))
    caveat = (
        "GDN and every GDN-initialised arm (G, E, C's network) have seen these S-train "
        "frames; gdn and those arms are inflated"
    )
    res = dict(n=len(rows), groups=len(gk), seen_caveat=caveat)
    for i in INPUTS:
        mean = {a: float(np.mean([r[i][a]["disp"] for r in rows])) for a in SYNTH}
        echo = {a: float(np.median([r[i][a]["echo"] for r in rows])) for a in SYNTH}
        res[i] = dict(mean=mean, echo=echo)
        for a, b in (("E", "G"), ("C", "G"), ("G", "gdn"), ("E", "gdn"), ("C", "gdn"),
                     ("C", "phys"), ("CDC", "C")):  # fmt: skip
            v = np.array([r[i][a]["disp"] - r[i][b]["disp"] for r in rows])
            by = {k: v[np.array(groups) == k].mean() for k in gk}
            res[i][f"{a}_minus_{b}"] = dict(
                mean=float(v.mean()), median=float(np.median(v)),
                ci=cluster_bootstrap(v.tolist(), groups), wins=int((v > 0).sum()),
                group_wins=int(sum(m > 0 for m in by.values())))  # fmt: skip
    # auditor T-D1, descriptive: eval-p split by field max (GDN diverges on > 18 px in training)
    big = np.array([r["p_fieldmax"] > 18 for r in rows])
    res["p_by_fieldmax"] = {
        k: dict(n=int(s.sum()), mean={a: float(np.mean([r["p"][a]["disp"] for r, m in
                                                         zip(rows, s, strict=True) if m]))
                                      for a in SYNTH} if s.any() else None)
        for k, s in (("le18", ~big), ("gt18", big))
    }  # fmt: skip
    res["clamp_policy"] = "every arm and GDN clamped to [0, 1] before display PSNR and echo"
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))


def do_r20(args):
    from r_gyroblur_real import encode
    from s73_g2 import S70

    from gyrorestore.operator import MotionBlur

    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    phys, nets = physics(dev), hybrids(dev)
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"]:
        folder = out / scene
        folder.mkdir(exist_ok=True)
        if (folder / "info.json").exists():
            continue
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        y = d["y"].float()
        op = MotionBlur(d["poses"].float().to(dev), d["masses"].float().to(dev),
                        tuple(y.shape[-2:]), cache_entries=160_000_000)  # fmt: skip
        t0 = time.time()
        outs, sigma = restore_all(y, op, d["geometric_support"], phys, nets, dev)
        for arm in ("E", "C", "G", "phys"):
            Image.fromarray(encode(outs[arm].clamp(0, 1))).save(folder / f"{arm}.png")
            sidecar(folder / f"{arm}.png")
        (folder / "info.json").write_text(json.dumps(dict(sigma=sigma, seconds=round(time.time()
                                                     - t0, 1))) + "\n")  # fmt: skip
        sidecar(folder / "info.json")
        print("R20", scene, round(time.time() - t0, 1), flush=True)
    print("R20_DONE", flush=True)


def page_html(listing, title):
    css = (
        "body{font:14px system-ui;margin:16px;background:#f6f6f4;color:#222}"
        "img{max-width:100%;display:block;margin:4px 0}"
        "section{margin:24px 0;padding-bottom:16px;border-bottom:1px solid #ccc}"
        ".q{margin-right:24px}label{margin:0 6px}"
        "textarea{width:100%;height:220px;font:13px monospace}.hint{color:#666;margin:0}"
    )

    def radios(item, k):
        return "".join(f'<label><input type="radio" name="{item}-{k}" value="{v}">{v}</label>'
                       for v in [*LETTERS, "-"])  # fmt: skip

    body = "".join(
        f'<section><h2>{it["item"]}</h2><p class="hint">input | {" | ".join(LETTERS)}</p>'
        + "".join(f'<img src="strips/{s}" loading="lazy">' for s in it["strips"])
        + f'<div><span class="q">best overall: {radios(it["item"], "best")}</span> '
        f'<span class="q">least ghosting: {radios(it["item"], "ghost")}</span></div></section>'
        for it in listing)  # fmt: skip
    names = json.dumps([it["item"] for it in listing])
    js = (
        "function upd(){document.getElementById('out').value='" + title + " answers\\n'"
        "+items.map(n=>{const g=k=>(document.querySelector("
        "`input[name=\"${n}-${k}\"]:checked`)||{value:'?'}).value;"
        "return `${n}: best=${g('best')} ghost=${g('ghost')}`}).join('\\n')}"
        "document.addEventListener('change',upd);upd();"
    )
    intro = (
        "Per item: first panel is the blurry input, then A | B | C | D. Pick the best overall "
        'and the least ghosting; "-" = no preference. Copy the answers box at the bottom.'
    )
    return (
        f'<!doctype html><meta charset="utf-8"><title>{title}</title><style>{css}</style>'
        f"<h1>{title}</h1><p>{intro}</p>{body}<h2>Answers</h2>"
        f'<textarea id="out" readonly></textarea><script>const items={names};{js}</script>\n'
    )


def do_gallery(args):
    from s73_g2 import S70
    from s77r_eval import strips

    out, page = Path(args.out), Path(args.page)
    (page / "strips").mkdir(parents=True, exist_ok=True)
    plan = json.loads((S70 / "plan.json").read_text())

    def src(scene, arm):
        return (S70 / scene / f"{arm}.png") if arm == "gdn_cached" else out / scene / f"{arm}.png"

    rng = random.Random("s77t-r20-items")
    items = [dict(scene=s, arms=None) for s in plan["scenes"]]
    items += [
        dict(scene=s, arms=[rng.choice(FOUR)] * 4) for s in rng.sample(plan["scenes"], N_CATCH)
    ]
    rng.shuffle(items)
    key, listing = {}, []
    for i, it in enumerate(items, 1):
        name = f"Q{i:02d}"
        order = it["arms"] or random.Random(f"s77t-r20-key-{name}").sample(FOUR, 4)
        key[name] = dict(scene=it["scene"], catch=it["arms"] is not None,
                         **dict(zip(LETTERS, order, strict=True)))  # fmt: skip
        names = strips(page, name, it["scene"], [src(it["scene"], a) for a in order], plan)
        listing.append(dict(item=name, strips=names))
    path = out / "blind_key.json"
    path.write_text(json.dumps(key, indent=1) + "\n")
    sidecar(path)
    (page / "index.html").write_text(page_html(listing, "R20 blind four-way (§77t)"))
    sidecar(page / "index.html")
    print("KEY_SHA256", sha256(path), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["cache", "synth", "stats", "r20", "gallery"])
    a.add_argument("--out", required=True)
    a.add_argument("--page")
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    modes = dict(cache=do_cache, synth=do_synth, stats=do_stats, r20=do_r20, gallery=do_gallery)
    modes[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
