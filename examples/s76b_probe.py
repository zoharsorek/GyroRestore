#!/usr/bin/env python3
"""019 §76 step 0b: does the physics solve beat GyroDeblurNet in the bands the gyro kernel kept?

Per 128-px Hann tile (stride 64, fully inside the support), |H_loc|² of the H the restorers use
(§75a `spectrum`); bands by FFT radius P_0 = [32, 64], P_1 = [16, 32), P_2 = [8, 16); inside each
tile and band the bins are split into |H_loc|² quintiles (Q5 highest). E(arm, band, quintile) =
pooled |F((enc x − enc X)·win)|². Ratio ρ = E(x_phys) / E(GDN) per crop.

Rungs: R0 = H·X, R1 = dataset blur, R3 = full chain, Herr = H·X + replayed noise with the
restorers given H scaled ×1.15 about the mid pose. Arms: x_phys (decides: one stage, ρ₁, 20 CG
steps, raw solve clamped to [−0.1, 1.1]), phys_den (that stage denoised), current8 (§70 baseline),
GDN on the field of the H our solve uses. CPU only.

    python examples/s76b_probe.py run --out DIR
    python examples/s76b_probe.py stats --out DIR
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import s72_b1b as b1b  # noqa: E402
from s71_phase0 import gdn_field  # noqa: E402
from s73_b2 import B1B_SEEN, FLOOR, restore  # noqa: E402
from s75a_nullband import BENCH, enc, perturb, rings, save, spectrum  # noqa: E402
from s_fair_eval import light_y  # noqa: E402

from gyrorestore import gyrodeblur, hprime, rsblur  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

S75A = [1968, 2476, 2691, 2710, 2717, 4194, 4487]
N_CROPS, TILE, STRIDE, SHAPE = 8, 128, 64, (384, 384)
RUNGS = ("R0", "R1", "R3", "Herr")
ARMS = ("x_phys", "phys_den", "current8", "gdn")
BANDS = {"P0": (32, 64), "P1": (16, 31), "P2": (8, 15)}


def pick_crops():
    used = set(B1B_SEEN) | set(S75A)
    for line in (BENCH / "s73-b2/g1/rows.jsonl").read_text().splitlines():
        used.add(json.loads(line)["case"])
    for row in json.loads((BENCH / "s74-diag/validation.json").read_text())["rows"]:
        used.add(row["case"])
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in used]
    return sorted(random.Random("s76b").sample(crops, N_CROPS), key=lambda c: c["case"])


def physics(y, op, dru):
    """The branch input: DPIR stage 1 (ρ = 0.23σ²/(49/255)²), 20 CG steps; raw and denoised."""
    support = op.mask.cpu()
    mask = support & ~torch.from_numpy(light_y(y.permute(1, 2, 0)))
    sigma = max(blind_sigma(y.permute(1, 2, 0).numpy(), mask.numpy()), FLOOR)
    den = lambda z, s: gamma_denoise(dru, z, s, sigma_map=False)  # noqa: E731
    res = restore_pnp(y, op.forward, op.adjoint, den, noise_sigma=sigma, stages=1, cg_steps=20,
                      rtol=1e-6, mask=mask[None].expand_as(y).contiguous())  # fmt: skip
    return res.solves[0].image.clamp(-0.1, 1.1), res.image


def run(args):
    dru = load_drunet(b1b.DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3)
    gdn = gyrodeblur.load_network(b1b.GDN)
    stream, mats = hprime.stream(b1b.ROOT), rsblur.matrices()
    out = Path(args.out)
    crops = pick_crops()
    save(dict(crops=crops), out / "crops.json")
    for it in crops:
        path = out / f"{it['case']}.pt"
        if path.exists():
            continue
        h, w, _, im = b1b.build(it["case"], it["top"], it["left"], stream, mats)
        kw = dict(cache_entries=50_000_000, gather_adjoint=False)
        op_true = MotionBlur(h.float(), w.float(), SHAPE, **kw)
        op_pert = MotionBlur(perturb(h).float(), w.float(), SHAPE, **kw)
        hx = op_true.forward(im["X"]).float()
        ys = dict(R0=hx, R1=im["R1"].float(), R3=im["R3"].float(),
                  Herr=(hx + (im["R3"] - im["R2b"])).float())  # fmt: skip
        rec = dict(X=im["X"].half(), h=h, h_pert=perturb(h), w=w)
        with torch.no_grad():
            for rung, y in ys.items():
                op = op_pert if rung == "Herr" else op_true
                raw, den = physics(y, op, dru)
                c8, _ = restore(y, op, dru, op.mask.cpu(), "baseline", "box5")
                g = gyrodeblur.predict(gdn, y, gdn_field(op, SHAPE))
                rec[rung] = dict(y=y.half(), x_phys=raw, phys_den=den, current8=c8.image, gdn=g)
                print(f"RUN {it['case']} {rung}", flush=True)
        save(rec, path)
    print("RUN_DONE", flush=True)


def energies(x, ref, op):
    """{band: [E per quintile 1..5]} pooled over tiles; x, ref encoded C×H×W."""
    support = op.mask.cpu()
    ring = rings()
    win = torch.hann_window(TILE, periodic=True, dtype=torch.float64)
    win = win[:, None] * win[None, :]
    e = {b: np.zeros(5) for b in BANDS}
    n_tiles = 0
    for ty in range(0, SHAPE[0] - TILE + 1, STRIDE):
        for tx in range(0, SHAPE[1] - TILE + 1, STRIDE):
            if not bool(support[ty : ty + TILE, tx : tx + TILE].all()):
                continue
            n_tiles += 1
            mtf = spectrum(op, ty + TILE // 2, tx + TILE // 2, SHAPE, "cpu")
            d = (x - ref)[:, ty : ty + TILE, tx : tx + TILE] * win
            pd = torch.fft.fft2(d).abs().square().sum(0)
            for b, (lo, hi) in BANDS.items():
                sel = (ring >= lo) & (ring <= hi)
                m, p = mtf[sel], pd[sel]
                edges = torch.quantile(m, torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=m.dtype))
                q = torch.bucketize(m, edges)
                for k in range(5):
                    e[b][k] += float(p[q == k].sum())
    return {b: v.tolist() for b, v in e.items()}, n_tiles


def stats(args):
    out = Path(args.out)
    crops = json.loads((out / "crops.json").read_text())["crops"]
    rows = {}
    for it in crops:
        d = torch.load(out / f"{it['case']}.pt", weights_only=True)
        ref = enc(d["X"].float())
        row = {}
        for rung in RUNGS:
            op = MotionBlur((d["h_pert"] if rung == "Herr" else d["h"]).float(), d["w"].float(),
                            SHAPE, cache_entries=0)  # fmt: skip
            row[rung] = {}
            for arm in ARMS:
                row[rung][arm], row[rung]["tiles"] = energies(enc(d[rung][arm].float()), ref, op)
        rows[it["case"]] = row
        print(f"STATS {it['case']} tiles {row['R0']['tiles']}", flush=True)

    def ratios(rung, arm, band, quints):
        return [sum(r[rung][arm][band][k] for k in quints)
                / sum(r[rung]["gdn"][band][k] for k in quints) for r in rows.values()]  # fmt: skip

    table = {}
    for rung in RUNGS:
        for arm in ("x_phys", "phys_den", "current8"):
            for band in BANDS:
                for name, qs in (("Q5", [4]), ("Q1-2", [0, 1])):
                    rho = ratios(rung, arm, band, qs)
                    table[f"{rung}/{arm}/{band}/{name}"] = dict(
                        ratios=rho, wins=sum(x < 1 for x in rho), median=float(np.median(rho))
                    )
    gate = {r: table[f"{r}/x_phys/P0/Q5"] for r in ("R3", "Herr")}
    passed = all(g["wins"] >= 5 and g["median"] < 1 for g in gate.values())
    comp = {r: sum(x > 1 for x in table[f"{r}/x_phys/P0/Q1-2"]["ratios"]) for r in ("R3", "Herr")}
    separates = all(v >= 5 for v in comp.values())
    res = dict(passed=passed, gate=gate, complement_losses=comp, separates=separates,
               table=table, crops=[c["case"] for c in crops])  # fmt: skip
    save(res, out / "summary.json")
    print(
        "PROBE",
        "PASS" if passed else "FAIL",
        {r: (g["wins"], round(g["median"], 3)) for r, g in gate.items()},
        "complement",
        comp,
        "separates" if separates else "DOES NOT SEPARATE",
        flush=True,
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["run", "stats"])
    a.add_argument("--out", required=True)
    args = a.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    run(args) if args.mode == "run" else stats(args)


if __name__ == "__main__":
    sys.exit(main())
