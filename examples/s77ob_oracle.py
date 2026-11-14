#!/usr/bin/env python3
"""019 §77o-b: §77o with the zero frame removed, plus the frame's own cost (dev crops, MPS).

§77o's hx-based observations were zero outside H's support (MotionBlur.forward masks), a black
frame over ~20% of the 384² crop that Y does not have. Here:
  framed vs filled  hx_framed = H·x as in §77o/E1; hx_filled = H·x inside the support, avg_blur
                    outside (≈ 52 dB agreement inside). Frame cost per method = filled − framed.
  rungs none, g005  E1 rungs (i) y = hx and (ii) y = hx + 0.005·n (torch seed = case), framed and
                    filled, ours and GDN (exact field): the frame's effect on E1's ours − GDN.
  O0, O0z           Y, and Y with the frame zeroed (same noise realisation).
  PG oracle arms    on hx_filled through the RSBlur render (seed case+1, as §77o):
                    O2f, O3f (diag, cap 1), O3uf (diag, cap 25), Ocf (no noise),
                    O4f full 3×3 per-pixel covariance oracle (whitening eigenvalues capped at 5),
                    Oaf  E1's blind noise-map mode "a" (s73_b2.restore), descriptive.
  GDN               gdn on Y, O0z, O2f, none/g005 framed and filled.
The bias anchor (B1) stays framed: b_i = (O2 − gdn_O2)_i from §77o's rows (same crops and seeds)
− E1 pg, with E1's own uncertainty in a joint bootstrap (§77o C1).

    python examples/s77ob_oracle.py run --out DIR --device mps [--limit N] [--case N]
    python examples/s77ob_oracle.py stats --out DIR
"""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from s77_e1 import psnr, save  # noqa: E402
from s77o_oracle import render  # noqa: E402

BENCH = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
OURS = ("none_framed", "none_filled", "g005_framed", "g005_filled", "O0", "O0z",
        "O2f", "O3f", "O3uf", "Ocf", "O4f", "Oaf")  # fmt: skip
GDN = ("gdn_none_framed", "gdn_none_filled", "gdn_g005_framed", "gdn_g005_filled",
       "gdn", "gdn_O0z", "gdn_O2f")  # fmt: skip


def whitener(signal, draw, mats, sigma, cap=25.0):
    """Per-pixel W = σ_ref·Σ^{-1/2} (H×W×3×3) for render's output noise: out_j = Σ_c n_c B_cj with
    B = diag(gains)·(ccm @ xyz2lin), var(n_c) = shot·raw_c + read, so Σ = Bᵀ diag(v) B. The
    weights W² have eigenvalues capped at `cap` (as O3u caps the diagonal weights)."""
    ccm, lin2xyz, xyz2lin = (m.double() for m in mats)
    gains = torch.tensor([draw.gain_r, 1.0, draw.gain_b], dtype=torch.float64)
    raw = signal.permute(1, 2, 0).double() @ lin2xyz @ torch.linalg.inv(ccm) / gains
    v = draw.shot * raw.clamp_min(0) + draw.read  # H × W × 3
    b = gains[:, None] * (ccm @ xyz2lin)
    cov = torch.einsum("ci,hwc,cj->hwij", b, v, b)
    lam, vec = torch.linalg.eigh(cov)
    root = (sigma / lam.clamp_min(1e-12).sqrt()).clamp(max=cap**0.5)
    return (vec * root[..., None, :]) @ vec.transpose(-1, -2)  # symmetric


def mix(w, img):
    """Apply the per-pixel 3×3 W to a C×H×W image (W symmetric, so this is also its adjoint)."""
    return torch.einsum("hwij,jhw->ihw", w, img)


def one(item, dev, dru, gdn, stream, mats):
    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s72_b1b import crop, load
    from s73_b2 import restore
    from s_fair_eval import light_y
    from scipy.ndimage import binary_erosion

    from gyrorestore import gyrodeblur, hprime, rsblur
    from gyrorestore.benchmark import K
    from gyrorestore.drunet import gamma_denoise
    from gyrorestore.operator import MotionBlur
    from gyrorestore.perturb import Perturbation
    from gyrorestore.pnp import blind_sigma, restore_pnp

    case, top, left = item["case"], item["top"], item["left"]
    g = hprime.geometry(case, 0, Perturbation(), (top, left), 81, *stream, K)
    g = replace(g, white=torch.zeros_like(g.white), noise=torch.zeros_like(g.noise))
    h, w = hprime.poses(g)
    op = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384), cache_entries=50_000_000)
    support = op.mask.cpu()
    x, blur, sat = (crop(load(n, case), top, left) for n in ("sharp", "avg_blur", "sat_mask"))
    hx = MotionBlur(h.double(), w.double(), (384, 384), cache_entries=0).forward(x.double())
    hx = hx.float()
    hxf = torch.where(support, hx, blur)
    draw = rsblur.sample(np.random.default_rng(case))
    zero = torch.zeros_like(sat)
    y, _ = render(blur, sat, draw, mats, seed=case + 1)
    y2f, std2f = render(hxf, zero, draw, mats, seed=case + 1)
    ycf, _ = render(hxf, zero, draw, mats)
    n005 = torch.randn(hx.shape, generator=torch.Generator().manual_seed(case)) * 0.005
    scope = masks(x, support)["score"]
    den = lambda z, s: gamma_denoise(dru, z, s, sigma_map=False)  # noqa: E731

    def current8(obs, noise_map=None, cap=None, whiten=None):
        mask = support & ~torch.from_numpy(light_y(obs.permute(1, 2, 0)))
        sigma = max(blind_sigma(obs.permute(1, 2, 0).numpy(), mask.numpy()), 0.005)
        kw, fwd, adj, data = {}, op.forward, op.adjoint, obs.to(dev)
        if noise_map is not None and cap is None:
            kw = dict(noise_map=noise_map.clamp_min(1e-3).to(dev))
        elif noise_map is not None:
            root = (sigma / noise_map.clamp_min(1e-3)).square().clamp(max=cap).sqrt().to(dev)
            fwd = lambda v: op.forward(v) * root  # noqa: E731
            adj = lambda r: op.adjoint(r * root)  # noqa: E731
            data, kw = data * root, dict(initial=obs.to(dev))
        elif whiten is not None:
            wm = whitener(whiten, draw, mats, sigma).float().to(dev)
            fwd = lambda v: mix(wm, op.forward(v))  # noqa: E731
            adj = lambda r: op.adjoint(mix(wm, r))  # noqa: E731
            data, kw = mix(wm, data), dict(initial=obs.to(dev))
        res = restore_pnp(data, fwd, adj, den, noise_sigma=sigma, stages=8, cg_steps=1500,
                          rtol=1e-6, mask=mask.to(dev)[None].expand_as(obs).contiguous(),
                          **kw)  # fmt: skip
        return res.image.cpu(), dict(sigma=sigma, unconverged=sum(not s.converged
                                                                  for s in res.solves))  # fmt: skip

    def mode_a(obs):
        res, info = restore(obs.to(dev), op, dru, support, "a", "box5")
        bad = sum(not s.converged for s in res.solves)
        return res.image.cpu(), dict(sigma=info["sigma_ref"], unconverged=bad)

    obs = {"none_framed": hx, "none_filled": hxf, "g005_framed": hx + n005,
           "g005_filled": hxf + n005, "O0": y, "O0z": y * support, "O2f": y2f}  # fmt: skip
    field = gdn_field(op, (384, 384)).to(dev)
    row, out, t0 = dict(case=case, group=item["group"], box=[top, left]), {}, time.time()
    for name in ("none_framed", "none_filled", "g005_framed", "g005_filled", "O0", "O0z", "O2f"):
        out[name] = current8(obs[name])
    out["O3f"] = current8(y2f, noise_map=std2f)
    out["O3uf"] = current8(y2f, noise_map=std2f, cap=25.0)
    out["O4f"] = current8(y2f, whiten=hxf)
    out["Ocf"] = current8(ycf)
    out["Oaf"] = mode_a(y2f)
    with torch.no_grad():
        for name in ("none_framed", "none_filled", "g005_framed", "g005_filled", "O0z", "O2f"):
            out[f"gdn_{name}"] = (gyrodeblur.predict(gdn, obs[name].to(dev), field).cpu(), {})
        out["gdn"] = (gyrodeblur.predict(gdn, y.to(dev), field).cpu(), {})
    for arm in OURS + GDN:
        img, info = out[arm]
        row[arm] = dict(disp=psnr(img, x, scope, True), lin=psnr(img, x, scope, False), **info)
    # seam guard (B2): the filled signal against avg_blur in a 3 px band just inside the support
    inner = torch.from_numpy(binary_erosion(support.numpy(), np.ones((7, 7), bool)))
    band = support & ~inner
    row["seam_abs"] = float((hx - blur)[:, band].abs().mean())
    row["seam_psnr"] = float(-10 * torch.log10(((hx - blur)[:, band] ** 2).mean()))
    row["frame_frac"] = float(1 - support.float().mean())
    row["seconds"] = round(time.time() - t0, 1)
    return row


def run(args):
    import s72_b1b as b1b
    from s73_b2 import B1B_SEEN
    from s77_e1 import SSD_ROOT, split_stream

    from gyrorestore import gyrodeblur, rsblur
    from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet

    torch.manual_seed(0)
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    crops = json.loads(b1b.CROPS.read_text())["crops"]
    if args.case:  # smoke on a crop outside the set
        crops = [dict(c, group=-1) for c in crops if c["case"] == args.case]
    else:
        crops = [c for c in crops if c["case"] not in B1B_SEEN]
    dru = load_drunet(b1b.DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    gdn = gyrodeblur.load_network(b1b.GDN, device=args.device)
    stream, mats = split_stream(SSD_ROOT, "train"), rsblur.matrices()
    path = out / "rows.jsonl"
    done = (
        {json.loads(r)["case"] for r in path.read_text().splitlines()} if path.exists() else set()
    )
    todo = [c for c in crops if c["case"] not in done][: args.limit]
    with open(path, "a") as fh:
        for item in todo:
            row = one(item, dev, dru, gdn, stream, mats)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print("DONE", item["case"], row["seconds"], flush=True)
    print("RUN_COMPLETE", len(done) + len(todo), "of", len(crops))


def stats(args):
    from s_fair_eval import cluster_bootstrap

    out = Path(args.out)
    rows = [json.loads(r) for r in (out / "rows.jsonl").read_text().splitlines()]
    old = {
        json.loads(r)["case"]: json.loads(r)
        for r in (BENCH / "s77o-oracle/rows.jsonl").read_text().splitlines()
    }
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
                    ci=cluster_bootstrap(v.tolist(), groups.tolist()),
                    wins=int((v > 0).sum()),
                    group_wins=int(sum(m > 0 for m in by.values())))  # fmt: skip

    def joint(v):  # mean_o(v) + E1 pg, groups and E1 blocks resampled independently
        boot = np.array([v[g].mean() for g, _ in picks]) + anchor
        return dict(mean=float(v.mean() + e1d.mean()),
                    ci=np.percentile(boot, [2.5, 97.5]).tolist())  # fmt: skip

    res = dict(n=len(rows), groups=len(gk), e1_pg=float(e1d.mean()))
    res["mean_disp"] = {a: float(np.mean([r[a]["disp"] for r in rows])) for a in OURS + GDN}
    # frame cost (filled − framed) per method and noise level, and its net effect on ours − GDN
    for lvl, (filled, framed) in {"none": ("none_filled", "none_framed"),
                                  "g005": ("g005_filled", "g005_framed"),
                                  "pg_dataset": ("O0", "O0z")}.items():  # fmt: skip
        ours, gd = d(filled, framed), d(f"gdn_{filled}" if lvl != "pg_dataset" else "gdn",
                                         f"gdn_{framed}")  # fmt: skip
        res[f"frame_cost_{lvl}"] = dict(
            ours=plain(ours), gdn=plain(gd), net_ours_minus_gdn=plain(-(ours - gd))
        )  # framed-vs-filled change in ours − GDN: (o_fr − g_fr) − (o_fi − g_fi)
        res[f"frame_cost_{lvl}"]["E1_unaffected"] = bool(
            -0.3 <= res[f"frame_cost_{lvl}"]["net_ours_minus_gdn"]["ci"][0]
            and res[f"frame_cost_{lvl}"]["net_ours_minus_gdn"]["ci"][1] <= 0.3
        )
    for lvl in ("none", "g005"):
        res[f"ours_minus_gdn_{lvl}"] = {k: plain(d(f"{lvl}_{k}", f"gdn_{lvl}_{k}"))
                                        for k in ("framed", "filled")}  # fmt: skip
    # B1: framed bias from §77o's rows (same crops, seeds); filled arms corrected against it
    seen = np.array([old[r["case"]]["O2"]["disp"] - old[r["case"]]["gdn_O2"]["disp"] for r in rows])
    res["bias_hat_framed"] = dict(mean=float(seen.mean() - e1d.mean()))
    seen_f = d("O2f", "gdn_O2f")
    res["bias_filled_minus_framed"] = plain(seen_f - seen)
    for arm in ("O0", "O2f", "O3f", "O3uf", "O4f", "Ocf", "Oaf"):
        res[f"{arm}_minus_gdn"] = plain(d(arm, "gdn"))
        res[f"{arm}_corr"] = joint(d(arm, "gdn") - seen)
    res["O2f_minus_O0"] = plain(d("O2f", "O0"))
    for a, b in (("O3f", "O2f"), ("O4f", "O2f"), ("O4f", "O3uf"), ("Oaf", "O2f"), ("Ocf", "O3f")):
        res[f"{a}_minus_{b}"] = plain(d(a, b))
    best = max(("O3f", "O3uf", "O4f"), key=lambda a: res[f"{a}_corr"]["mean"])
    if any(res[f"{a}_corr"]["ci"][0] > 0 for a in ("O2f", best)) and (
        res["O0_minus_gdn"]["ci"][1] < 0
    ):
        verdict = "scale the correction head (target best − O0)"
    elif res[f"{best}_corr"]["mean"] <= -1 and res[f"{best}_corr"]["ci"][1] < 0:
        verdict = "correction-head line closed"
    else:
        verdict = "inconclusive"
    res["decision"] = dict(noise_oracle=best, verdict=verdict)
    res["repro_vs_s77o"] = dict(
        O0=float(max(abs(r["O0"]["disp"] - old[r["case"]]["O0"]["disp"]) for r in rows)),
        gdn=float(max(abs(r["gdn"]["disp"] - old[r["case"]]["gdn"]["disp"]) for r in rows)),
    )
    res["unconverged"] = {a: sum(r[a].get("unconverged", 0) for r in rows) for a in OURS}
    res["seam_psnr"] = dict(median=float(np.median([r["seam_psnr"] for r in rows])),
                            min=float(np.min([r["seam_psnr"] for r in rows])))  # fmt: skip
    res["frame_frac"] = dict(median=float(np.median([r["frame_frac"] for r in rows])))
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["run", "stats"])
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--limit", type=int)
    a.add_argument("--case", type=int)
    args = a.parse_args()
    {"run": run, "stats": stats}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
