#!/usr/bin/env python3
"""019 §77o: oracle bounds — how far could repairing the measurement take the exact-H chain?

TRAIN dev crops: the 51 §72 held-out crops (11 scene groups; GyroDeblurNet trained on these frames,
so every comparison is biased towards it). The observation is rendered stage by stage with the
RSBlur formula (rsblur.synthesize; numpy RNG as s77_sweep.pg_observe, platform-stable):
  Y   = render(avg_blur, sat_mask, noise)     the dataset-like y (objects, saturation, colour, PG)
  Yc  = render(H·x, 0, no noise)              the consistent version (y = Hx through the camera)
  bad = §72 fg_mask(avg_blur, H·x) ∪ dilate3(sat_mask > 0 ∪ render(avg_blur, sat_mask) ≥ 0.98)
Arms (all current8 = the paper's restorer with the exact H):
  O0  Y as is (E1 STD-style baseline)
  O1  Y, bad pixels dropped from the data term (oracle "detect and down-weight")
  O2  render(H·x, 0, noise): the same camera noise on a consistent signal (oracle "repair": the
      best any measurement-correction head could hand the solver)
  O3  O2 + oracle per-pixel data weights (σ_ref/σ_i)², capped at 1: σ_i the exact PG std
      through gains/CCM, σ_ref the same blind σ as O2 (restore_pnp noise_map); schedule unchanged
  Oc  Yc, noise-free (descriptive: what noise costs)
  GDN GyroDeblurNet on Y with the exact-gyro field (the reference); also on O2's y (descriptive)
Scored on the §68 central-192 scope, display PSNR primary.

    python examples/s77o_oracle.py run --out DIR [--device mps] [--limit N]
    python examples/s77o_oracle.py stats --out DIR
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

ARMS = ("O0", "O1", "O2", "O3", "O3u", "Oc", "gdn", "gdn_O2")
E1_PG = -0.94  # §77 E1, S-test (unseen by GDN), PG rung: ours − GDN exact (A1 bias anchor)


def render(blur, sat, draw, mats, seed=None):
    """rsblur.synthesize on C×H×W linear (float64; numpy RNG when seed is not None).
    Returns (out, std): std is the exact per-pixel noise std before clipping (zeros if no noise)."""
    ccm, lin2xyz, xyz2lin = (m.double() for m in mats)
    gains = torch.tensor([draw.gain_r, 1.0, draw.gain_b], dtype=torch.float64)
    x = torch.clip(
        blur.permute(1, 2, 0).double() + draw.alpha * sat.permute(1, 2, 0).double(), 0, 1
    )
    x = x @ lin2xyz @ torch.linalg.inv(ccm) / gains
    out_map = (gains[:, None] * (ccm @ xyz2lin)).square()  # var_out_j = sum_c (g_c M_cj)^2 v_c
    std = ((draw.shot * x.clamp_min(0) + draw.read) @ out_map).sqrt()
    if seed is not None:
        rng = np.random.default_rng(seed)
        x = torch.from_numpy(rng.poisson((x.clamp_min(0) / draw.shot).numpy()).astype(np.float64))
        x = x * draw.shot + torch.from_numpy(rng.standard_normal(x.shape)) * np.sqrt(draw.read)
    else:
        std = torch.zeros_like(std)
    x = torch.clip(x * gains, 0, 1)
    out = torch.clip(x @ ccm @ xyz2lin, 0, 1)
    return out.permute(2, 0, 1).float(), std.permute(2, 0, 1).float()


def one(item, dev, dru, gdn, stream, mats):
    from s68_controls import masks
    from s71_phase0 import gdn_field
    from s72_b1b import crop, load
    from s72_fgmask import fg_mask
    from s_fair_eval import light_y
    from scipy.ndimage import binary_dilation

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
    draw = rsblur.sample(np.random.default_rng(case))
    zero = torch.zeros_like(sat)
    y, _ = render(blur, sat, draw, mats, seed=case + 1)
    yc, _ = render(hx, zero, draw, mats)
    assert yc.shape == y.shape
    ydet, _ = render(blur, sat, draw, mats)
    y2, std2 = render(hx, zero, draw, mats, seed=case + 1)
    clipped = (sat.amax(0) > 0) | (ydet.amax(0) >= 0.98)
    bad = torch.from_numpy(binary_dilation(clipped.numpy(), np.ones((7, 7), bool)))
    bad = bad | fg_mask(blur, hx, support)
    scope = masks(x, support)["score"]
    den = lambda z, s: gamma_denoise(dru, z, s, sigma_map=False)  # noqa: E731

    def current8(obs, drop=None, noise_map=None, cap=None):
        mask = support & ~torch.from_numpy(light_y(obs.permute(1, 2, 0)))
        sigma = max(blind_sigma(obs.permute(1, 2, 0).numpy(), mask.numpy()), 0.005)
        if drop is not None:
            mask = mask & ~drop
        kw, fwd, adj, data = {}, op.forward, op.adjoint, obs.to(dev)
        if noise_map is not None and cap is None:
            # σ_ref = the same blind σ as O2, so only the relative per-pixel weights change
            kw = dict(noise_map=noise_map.clamp_min(1e-3).to(dev))
        elif noise_map is not None:
            # O3u: weights (σ_ref/σ_i)² capped at `cap`, not 1, applied as sqrt(w)·H and sqrt(w)·y
            # (restore_pnp caps its own noise_map weights at 1); ρ stays calibrated at σ_ref
            root = (sigma / noise_map.clamp_min(1e-3)).square().clamp(max=cap).sqrt().to(dev)
            fwd = lambda v: op.forward(v) * root  # noqa: E731
            adj = lambda r: op.adjoint(r * root)  # noqa: E731
            data, kw = data * root, dict(initial=obs.to(dev))
        res = restore_pnp(data, fwd, adj, den, noise_sigma=sigma, stages=8, cg_steps=1500,
                          rtol=1e-6, mask=mask.to(dev)[None].expand_as(obs).contiguous(),
                          **kw)  # fmt: skip
        return res.image.cpu(), dict(sigma=sigma, unconverged=sum(not s.converged
                                                                  for s in res.solves))  # fmt: skip

    field = gdn_field(op, (384, 384)).to(dev)
    out, row = {}, dict(case=case, group=item["group"], box=[top, left])
    t0 = time.time()
    out["O0"] = current8(y)
    out["O1"] = current8(y, drop=bad)
    out["O2"] = current8(y2)
    out["O3"] = current8(y2, noise_map=std2)
    out["O3u"] = current8(y2, noise_map=std2, cap=25.0)
    out["Oc"] = current8(yc)
    with torch.no_grad():
        out["gdn"] = (gyrodeblur.predict(gdn, y.to(dev), field).cpu(), {})
        out["gdn_O2"] = (gyrodeblur.predict(gdn, y2.to(dev), field).cpu(), {})
    for arm in ARMS:
        img, info = out[arm]
        row[arm] = dict(disp=psnr(img, x, scope, True), lin=psnr(img, x, scope, False), **info)
    row["bad_frac_scope"] = float(bad[scope].float().mean())
    row["sat_frac_scope"] = float((sat.amax(0) > 0)[scope].float().mean())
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
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in B1B_SEEN]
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
    groups = [r["group"] for r in rows]
    mean_disp = {a: float(np.mean([r[a]["disp"] for r in rows])) for a in ARMS}
    res = dict(n=len(rows), groups=len(set(groups)), mean_disp=mean_disp)
    for arm in ("O0", "O1", "O2", "O3", "O3u", "Oc"):
        for ref in ("gdn", "O0"):
            if arm == ref:
                continue
            d = [r[arm]["disp"] - r[ref]["disp"] for r in rows]
            by = {}
            for v, gr in zip(d, groups, strict=True):
                by.setdefault(gr, []).append(v)
            res[f"{arm}_minus_{ref}"] = dict(
                mean=float(np.mean(d)), median=float(np.median(d)), ci=cluster_bootstrap(d, groups),
                wins=int(sum(v > 0 for v in d)),
                group_wins=int(sum(np.mean(v) > 0 for v in by.values())),
            )  # fmt: skip
    # A1: per crop, b_i = (O2 − gdn_O2)_i − E1_PG is the GDN-seen bias on the PG rung;
    # arm_corr_i = (arm − gdn)_i − b_i. A2: decision on the corrected values, with CIs.
    bias = [r["O2"]["disp"] - r["gdn_O2"]["disp"] - E1_PG for r in rows]
    res["bias_hat"] = dict(mean=float(np.mean(bias)), ci=cluster_bootstrap(bias, groups))
    for arm in ("O0", "O2", "O3", "O3u"):
        d = [r[arm]["disp"] - r["gdn"]["disp"] - b for r, b in zip(rows, bias, strict=True)]
        by = {}
        for v, gr in zip(d, groups, strict=True):
            by.setdefault(gr, []).append(v)
        res[f"{arm}_corr"] = dict(
            mean=float(np.mean(d)), ci=cluster_bootstrap(d, groups),
            group_wins=int(sum(np.mean(v) > 0 for v in by.values())),
        )  # fmt: skip
    best = max(("O3", "O3u"), key=lambda a: res[f"{a}_corr"]["mean"])
    o0_loses = res["O0_minus_gdn"]["ci"][1] < 0
    if any(res[f"{a}_corr"]["ci"][0] > 0 for a in ("O2", best)) and o0_loses:
        verdict = "scale the correction head (target O3 - O0)"
    elif res[f"{best}_corr"]["mean"] <= -1 and res[f"{best}_corr"]["ci"][1] < 0:
        verdict = "correction-head line closed"
    else:
        verdict = "inconclusive"
    res["decision"] = dict(noise_oracle=best, verdict=verdict)
    res["unconverged"] = sum(r[a].get("unconverged", 0) for r in rows for a in ARMS)
    res["crops_with_saturation"] = int(sum(r["sat_frac_scope"] > 0 for r in rows))
    res["crops_with_bad_gt_1pct"] = int(sum(r["bad_frac_scope"] > 0.01 for r in rows))
    save(res, out / "claims.json")
    print(json.dumps(res, indent=1))


def anchor(args):
    """Amendment C1 (auditor, 15 Nov, after outputs): the corrected CIs with the E1 anchor's own
    uncertainty. arm_corr = mean_o[(arm − gdn) − (O2 − gdn_O2)] + mean_E1[ours − gdn_exact on pg];
    a joint bootstrap resamples §77o groups and E1 blocks independently (10k, rng 0). Existing E1
    rows only, no new look at the S-test. Plus C3 descriptives on O2 − O0. Writes anchor.json."""
    out, e1 = Path(args.out), Path(args.e1)
    rows = [json.loads(r) for r in (out / "rows.jsonl").read_text().splitlines()]
    blocks = json.loads((e1.parent / "s77-e1-prep/blocks.json").read_text())["blocks"]
    e1rows = [json.loads(line) for p in sorted((e1 / "all").glob("rows_*.jsonl"))
              for line in p.read_text().splitlines()]  # fmt: skip
    e1d = np.array([x["pg"]["ours"]["disp"] - x["pg"]["gdn_exact"]["disp"] for x in e1rows])
    e1cl = np.array([blocks[str(x["id"])] for x in e1rows])
    groups = np.array([r["group"] for r in rows])
    rng = np.random.default_rng(0)
    gk, bk = sorted(set(groups.tolist())), sorted(set(e1cl.tolist()))
    g_idx = [np.flatnonzero(groups == k) for k in gk]
    b_idx = [np.flatnonzero(e1cl == k) for k in bk]
    picks = [(np.concatenate([g_idx[i] for i in rng.choice(len(gk), len(gk))]),
              np.concatenate([b_idx[i] for i in rng.choice(len(bk), len(bk))]))
             for _ in range(10_000)]  # fmt: skip
    anchor_boot = np.array([e1d[b].mean() for _, b in picks])
    res = dict(e1_pg=dict(mean=float(e1d.mean()), n=len(e1d), blocks=len(bk),
                          ci=np.percentile(anchor_boot, [2.5, 97.5]).tolist()))  # fmt: skip

    def joint(d):
        d = np.asarray(d)
        boot = np.array([d[g].mean() for g, _ in picks]) + anchor_boot
        return dict(mean=float(d.mean() + e1d.mean()),
                    ci=np.percentile(boot, [2.5, 97.5]).tolist())  # fmt: skip

    seen = [r["O2"]["disp"] - r["gdn_O2"]["disp"] for r in rows]
    res["bias_hat"] = joint([-v for v in seen])
    res["bias_hat"]["mean"] = -res["bias_hat"]["mean"]
    res["bias_hat"]["ci"] = sorted(-v for v in res["bias_hat"]["ci"])
    for arm in ("O0", "O2", "O3", "O3u", "Oc"):
        res[f"{arm}_corr"] = joint(
            [r[arm]["disp"] - r["gdn"]["disp"] - s for r, s in zip(rows, seen, strict=True)]
        )
    best = max(("O3", "O3u"), key=lambda a: res[f"{a}_corr"]["mean"])
    res["decision_unchanged"] = dict(
        noise_oracle=best, corr_mean_gt_minus1=res[f"{best}_corr"]["mean"] > -1
    )
    d = np.array([r["O2"]["disp"] - r["O0"]["disp"] for r in rows])
    res["C3_O2_minus_O0"] = dict(
        mean=float(d.mean()), median=float(np.median(d)), negative=int((d < 0).sum()),
        worst=[dict(case=r["case"], O0=r["O0"]["disp"], O2=r["O2"]["disp"],
                    sigma_O0=r["O0"].get("sigma"), sigma_O2=r["O2"].get("sigma"),
                    sat=r["sat_frac_scope"], bad=r["bad_frac_scope"])
               for r in sorted(rows, key=lambda r: r["O2"]["disp"] - r["O0"]["disp"])[:6]],
    )  # fmt: skip
    save(res, out / "anchor.json")
    print(json.dumps(res, indent=1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["run", "stats", "anchor"])
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--limit", type=int)
    a.add_argument(
        "--e1", default=str(Path("/Volumes/PortableSSD/Zohar Research/benchmarks/s77-e1"))
    )
    args = a.parse_args()
    {"run": run, "stats": stats, "anchor": anchor}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
