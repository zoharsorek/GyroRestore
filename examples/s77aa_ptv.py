#!/usr/bin/env python3
"""019 §77aa: Poisson-TV/AdamW prox + frozen pretrained DRUNet (8 stages) on R20
(reports/s77aa-poisson-tv-preregistration.md).

select  λ_TV on the §77p pool's 8 val ids × 4 fixed GDN-recipe draws (256², exact H; the §77x
        samples and seeds): restore_poisson_tv with the solver defaults (AdamW lr 0.01, ≤ 500
        steps, KKT 1e-3) for each λ in LAMBDAS; λ* = highest mean display PSNR on the central
        160² ∧ support. C8 is read from §77x's select.json (same samples), not recomputed.
r20     examples/poisson_tv_drunet.py with λ* on the 20 R20 scenes, one MPS subprocess at a time
        (its own plan/results/hashes per scene); failures are recorded, not retried.
page    the §77y R20 page's images (copied, the old page untouched) + the PTV column, and a
        per-scene table: completed, stages at the cap, final-stage KKT, runtime.

    python examples/s77aa_ptv.py select --out DIR [--device mps] [--limit N]
    python examples/s77aa_ptv.py r20 --out DIR [--limit N]
    python examples/s77aa_ptv.py page --out DIR
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

LAMBDAS = (0.0, 1.0, 3.0, 10.0, 30.0)
STEPS, LR, KKT = 500, 0.01, 1e-3  # the solver's documented defaults; not tuned
SIGMA, TIE = 0.03, 0.1  # R20's fixed σ, also on val (auditor: λ_TV vs data scales with 1/σ²)
BENCH = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
S77X, S77Y = BENCH / "s77x-rl-sweep", BENCH / "s77y-r20"


def do_select(args):
    from s77x_rl_sweep import disp_psnr, pretrained

    from gyrorestore import rsblur
    from gyrorestore.operator import MotionBlur
    from gyrorestore.pnp import blind_sigma
    from gyrorestore.poisson_tv import restore_poisson_tv
    from gyrorestore.training.configs.s77p.prior import POOL
    from gyrorestore.training.datasets.exact_h import FLOOR, light_y, observe

    dev, out = torch.device(args.device), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    den, mats = pretrained(dev), rsblur.matrices()
    c8 = {
        (r["case"], r["draw"]): r["C8"]
        for r in json.loads((S77X / "select.json").read_text())["rows"]
    }
    manifest = json.loads((Path(POOL) / "manifest.json").read_text())
    rows = []
    for case in manifest["val"][: args.limit]:
        rec = torch.load(Path(POOL) / f"{case:06d}.pt", weights_only=True)
        x, support = rec["x"], rec["support"]
        op = MotionBlur(rec["h"].float().to(dev), rec["w"].float().to(dev), tuple(x.shape[-2:]),
                        cache_entries=50_000_000)  # fmt: skip
        inside = torch.zeros_like(support)
        inside[48:208, 48:208] = True
        for k in range(1):  # draw 0 only (cost; auditor-accepted)
            y = observe(rec, "dataset", np.random.default_rng([1, case, k]), mats).float()
            mask = support & ~light_y(y)
            sigma = SIGMA  # blind σ kept for the record only
            blind = max(blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy()), FLOOR)
            m3 = mask[None].expand_as(y).to(dev)
            row = dict(case=case, draw=k, sigma=sigma, blind_sigma=blind, C8=c8[(case, k)])
            for lam in LAMBDAS:
                t0 = time.time()
                res = restore_poisson_tv(y.to(dev).clamp_min(0), op.forward, den, noise_sigma=sigma,
                                         lambda_tv=lam, mask=m3, lr=LR, max_steps=STEPS,
                                         kkt_tolerance=KKT)  # fmt: skip
                row[f"tv{lam:g}"] = dict(
                    disp=disp_psnr(res.image, x, inside & support),
                    caps=sum(not s.converged for s in res.solves),
                    iters=[s.iterations for s in res.solves],
                    kkt_last=res.solves[-1].projected_kkt,
                    seconds=round(time.time() - t0, 1),
                )
            rows.append(row)
            print("VAL", case, k, {n: round(v["disp"], 2) for n, v in row.items()
                                   if isinstance(v, dict)}, flush=True)  # fmt: skip
    arms = [f"tv{lam:g}" for lam in LAMBDAS]
    means = {n: float(np.mean([r[n]["disp"] for r in rows])) for n in arms}
    order = sorted(arms, key=lambda n: -means[n])
    best = order[0]
    if means[order[0]] - means[order[1]] <= TIE:  # tie: the smaller λ (auditor)
        best = min(order[:2], key=lambda n: float(n[2:]))
    ranks = [sorted(arms, key=lambda n: -r[n]["disp"]) for r in rows]
    same = sum(rk.index(order[0]) < rk.index(order[1]) for rk in ranks)
    res = dict(n=len(rows), means=means, c8_mean=float(np.mean([r["C8"] for r in rows])),
               selected=best, lambda_tv=float(best[2:]), ranks=ranks,
               top_two_same_order=same, weak=bool(same < 6),
               caps={n: sum(r[n]["caps"] for r in rows) for n in arms},
               stages=8 * len(rows), rows=rows)  # fmt: skip
    from s77t_hybrid import sidecar

    (out / "select.json").write_text(json.dumps(res, indent=1) + "\n")
    sidecar(out / "select.json")
    print("SELECTED", best, json.dumps(means), "C8", res["c8_mean"], flush=True)


def do_r20(args):
    from s73_g2 import S70

    out = Path(args.out)
    lam = json.loads((out / "select.json").read_text())["lambda_tv"]
    repo = Path(__file__).resolve().parents[1]
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"][: args.limit]:
        dest = out / "r20" / scene
        if (dest / "results.json").exists():
            continue
        if dest.exists():  # a failed attempt: keep it aside, the runner never overwrites
            dest.rename(dest.with_name(f"{scene}.failed-{int(time.time())}"))
        inp = str(S70 / scene / "inputs.pt")
        cmd = [sys.executable, "examples/poisson_tv_drunet.py", "--input", inp,
               "--out", str(dest), "--lambda-tv", str(lam), "--steps", str(STEPS), "--lr", str(LR),
               "--kkt", str(KKT), "--device", "mps"]  # fmt: skip
        t0 = time.time()
        code = subprocess.run(cmd, cwd=repo).returncode
        print("R20", scene, "exit", code, round(time.time() - t0, 1), flush=True)
    print("R20_DONE", flush=True)


def do_page(args):
    from s77t_hybrid import sidecar
    from s77u_page import build

    out = Path(args.out)
    sel = json.loads((out / "select.json").read_text())
    rows = []
    for src in sorted(p for p in (S77Y / "images").iterdir() if p.is_dir()):
        scene, dest = src.name, out / "images" / src.name
        dest.mkdir(parents=True, exist_ok=True)
        for png in src.glob("*.png"):
            shutil.copy2(png, dest / png.name)
        run = out / "r20" / scene
        row = dict(case=scene, completed=(run / "results.json").exists())
        if row["completed"]:
            res = json.loads((run / "results.json").read_text())
            shutil.copy2(run / "output.png", dest / "PTV.png")
            row |= dict(iters=[s["iterations"] for s in res["solves"]],
                        caps=sum(not s["converged"] for s in res["solves"]),
                        kkt_last=res["solves"][-1]["projected_kkt"],
                        seconds=round(res["seconds"], 1))  # fmt: skip
        for png in dest.glob("*.png"):
            sidecar(png)
        rows.append(row)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sidecar(out / "rows.jsonl")
    lam = sel["lambda_tv"]
    columns = (
        ("y", "y: real (R20)"),
        ("C8", "CG + pretrained DRUNet (§70 stored)"),
        ("PRL", "penalised RL + pretrained DRUNet (§77y)"),
        ("RL5", "plain RL ×5 + pretrained (§77x)"),
        ("PTV", f"Poisson-TV/AdamW (λ {lam:g}) + pretrained DRUNet (§77aa)"),
        ("P0B", "ours: CG + our DRUNet (§77p, blind σ; others σ 0.03)"),
        ("GDN", "GDN (cached)"),
    )
    done = sum(r["completed"] for r in rows)
    note = (f"PTV = early-stopped AdamW (constant lr {LR:g}, cap {STEPS}); constant-lr Adam "
            "jitters near the optimum, so KKT ≤ 1e-3 is unreachable by design. PRL is the Poisson, "
            "no-TV reference but a different solver (EM), so PTV − PRL mixes TV and solver. "
            f"Inspection only: nothing is tuned or chosen on R20 (λ {lam:g} chosen on §77p val). "
            f"PTV completed {done}/{len(rows)} scenes. No real ground truth, so no PSNR. "
            "P0B uses blind σ, the others §70's σ 0.03.")  # fmt: skip
    build(out, columns, "§77aa R20: + Poisson-TV/AdamW + pretrained DRUNet, real", note)
    cells = "".join(
        f"<tr><td>{r['case']}</td><td>{'yes' if r['completed'] else 'FAILED/missing'}</td>"
        f"<td>{r.get('caps', '')}</td><td>{r.get('iters', '')}</td>"
        f"<td>{r['kkt_last']:.2e}</td><td>{r['seconds']}</td></tr>" if r["completed"] else
        f"<tr><td>{r['case']}</td><td>FAILED/missing</td><td></td><td></td><td></td><td></td></tr>"
        for r in rows
    )  # fmt: skip
    table = ("<h3>PTV per scene (8 stages; cap = inner AdamW stopped at "
             f"{STEPS} steps before KKT ≤ {KKT:g})</h3><table border=1><tr><th>scene</th>"
             "<th>completed</th><th>stages at cap</th><th>inner steps per stage</th>"
             "<th>final-stage KKT</th><th>seconds</th></tr>" + cells + "</table>")  # fmt: skip
    page = out / "images" / "index.html"
    page.write_text(page.read_text().replace("<table>", table + "<table>", 1))
    print("PAGE", page, done, len(rows), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["select", "r20", "page"])
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    {"select": do_select, "r20": do_r20, "page": do_page}[args.mode](args)


if __name__ == "__main__":
    main()
