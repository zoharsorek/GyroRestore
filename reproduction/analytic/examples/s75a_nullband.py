#!/usr/bin/env python3
"""019 §75a: does the B2-vs-reference difference energy sit in the assumed H's null band?

Per 128-px Hann tile fully inside the support (non-overlapping grid), |H_loc|² is the DTFT of the
operator's impulse response at the tile centre; null band N = |H_loc|² < NULL_THR (10 ρ₁, §71).
D = enc(x̂) − enc(x_ref) (B6 gamma/uint8 encoding, /255, channel-summed power), DC bin excluded.
  S = E_D(N) / E_D(C)        C: per radius ring, a random equal-count draw from the ring's
                             complement of N (seed "s75a"); rings where N > 0.5 of the ring are
                             excluded from both (their share of E_D(N) is reported)
  Q = E_D(¬N) / E_ref(¬N)    out-of-band difference energy relative to the reference's own
Label "null-band" iff S ≥ 2 AND Q < τ_Q; τ_Q = geometric midpoint of the class-A and class-B
median Q (GyroDeblurNet reference), fixed by the synthetic validation before any R20 read.

  synth  7 never-restored B1b crops, y = H·X + replayed noise. Class A: B2 with the exact H.
         Class B: B2 with H scaled ×1.15 about the mid pose. GyroDeblurNet gets the same H as B2.
  spot   class A of the first crop on CPU (MPS-fault rule)
  stats  gates (MPS spot, resolvability, attainability, separation) → validation.json
  real   R20 (only if validated): B2 (decides) and current8 (descriptive) vs gdn_cached

    python examples/s75a_nullband.py synth|spot --out DIR [--device mps|cpu]
    python examples/s75a_nullband.py stats --out DIR
    python examples/s75a_nullband.py real --out DIR --g2 DIR
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.linalg import fractional_matrix_power

sys.path.insert(0, str(Path(__file__).parent))
import s72_b1b as b1b  # noqa: E402
from r_gyroblur_real import encode  # noqa: E402
from s71_phase0 import blur_extent, gdn_field  # noqa: E402
from s73_b2 import B1B_SEEN, restore  # noqa: E402

from gyrorestore import gyrodeblur, hprime, rsblur  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402

BENCH = Path("/Volumes/PortableSSD/Zohar Research/benchmarks")
S70 = Path("../artifacts/real-development-stages-v1")
TILE, DTFT, N_CROPS, SCALE = 128, 256, 7, 1.15
NULL_THR, S_MIN, RING_MAX = 10 * 1.56e-4, 2.0, 0.5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(obj, path):
    torch.save(obj, path) if path.suffix == ".pt" else path.write_text(json.dumps(obj, indent=1))
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")


def enc(img):
    return torch.from_numpy(encode(img.float())).permute(2, 0, 1).double() / 255


def perturb(h):
    """H_i' = H_mid · (H_mid⁻¹ H_i)^SCALE: the exposure trajectory scaled about the mid pose."""
    h = h.cpu().double().numpy()
    mid = h[len(h) // 2]
    inv = np.linalg.inv(mid)
    out = [mid @ np.real(fractional_matrix_power(inv @ hi, SCALE)) for hi in h]
    return torch.from_numpy(np.stack(out))


def tiles(support):
    """Top-left corners of non-overlapping TILE tiles fully inside the support."""
    h, w = support.shape
    return [(y, x) for y in range(0, h - TILE + 1, TILE) for x in range(0, w - TILE + 1, TILE)
            if bool(support[y : y + TILE, x : x + TILE].all())]  # fmt: skip


def spectrum(op, cy, cx, shape, device):
    h, w = shape
    delta = torch.zeros(1, h, w, device=device)
    delta[0, cy, cx] = 1.0
    r = op.forward(delta)[0].cpu().double()
    canvas = torch.zeros(h + DTFT, w + DTFT, dtype=torch.float64)
    canvas[DTFT // 2 : DTFT // 2 + h, DTFT // 2 : DTFT // 2 + w] = r
    win = canvas[cy : cy + DTFT, cx : cx + DTFT]
    return torch.fft.fft2(torch.fft.ifftshift(win)).abs().square()[:: DTFT // TILE, :: DTFT // TILE]


def null_masks(op, corners, shape, device):
    return [spectrum(op, y + TILE // 2, x + TILE // 2, shape, device) < NULL_THR
            for y, x in corners]  # fmt: skip


def rings():
    f = torch.fft.fftfreq(TILE) * TILE
    return (f[:, None].square() + f[None, :].square()).sqrt().round().long()


def stat(d, ref, corners, nulls, seed):
    """S, Q and bookkeeping for difference d and reference ref (C×H×W, encoded)."""
    gen = torch.Generator().manual_seed(seed)
    ring = rings()
    win = torch.hann_window(TILE, periodic=True, dtype=torch.float64)
    win = win[:, None] * win[None, :]
    e_n = e_c = e_excl = e_out = r_out = area = 0.0
    for (y, x), n in zip(corners, nulls, strict=True):
        n = n.clone()
        n[0, 0] = False
        pd = torch.fft.fft2(d[:, y : y + TILE, x : x + TILE] * win).abs().square().sum(0)
        pr = torch.fft.fft2(ref[:, y : y + TILE, x : x + TILE] * win).abs().square().sum(0)
        out = ~n
        out[0, 0] = False
        e_out += float(pd[out].sum())
        r_out += float(pr[out].sum())
        area += float(n.double().mean())
        for k in ring.unique().tolist():
            in_ring = ring == k
            nk = n & in_ring
            cnt = int(nk.sum())
            if not cnt:
                continue
            if cnt > RING_MAX * int(in_ring.sum()):
                e_excl += float(pd[nk].sum())
                continue
            comp = (out & in_ring).nonzero()
            pick = comp[torch.randperm(len(comp), generator=gen)[:cnt]]
            e_n += float(pd[nk].sum())
            e_c += float(pd[pick[:, 0], pick[:, 1]].sum())
    return dict(S=e_n / e_c if e_c else None, Q=e_out / r_out if r_out else None,
                excluded_null_share=e_excl / (e_n + e_excl) if e_n + e_excl else None,
                null_area=area / len(corners), tiles=len(corners))  # fmt: skip


def seed_of(name):
    return int(hashlib.sha256(f"s75a-{name}".encode()).hexdigest()[:8], 16)


def pick_crops():
    used = set(B1B_SEEN)
    for line in (BENCH / "s73-b2/g1/rows.jsonl").read_text().splitlines():
        used.add(json.loads(line)["case"])
    for row in json.loads((BENCH / "s74-diag/validation.json").read_text())["rows"]:
        used.add(row["case"])
    crops = [c for c in json.loads(b1b.CROPS.read_text())["crops"] if c["case"] not in used]
    return sorted(random.Random("s75a").sample(crops, N_CROPS), key=lambda c: c["case"])


def run_restores(args, classes):
    dev = torch.device(args.device)
    dru = load_drunet(b1b.DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    gdn = gyrodeblur.load_network(b1b.GDN, device=args.device) if args.mode == "synth" else None
    stream, mats = hprime.stream(b1b.ROOT), rsblur.matrices()
    out = Path(args.out)
    crops = pick_crops()
    save(dict(crops=crops), out / "crops.json")
    for it in crops[:1] if args.mode == "spot" else crops:
        path = out / (f"spot_{it['case']}.pt" if args.mode == "spot" else f"{it['case']}.pt")
        if path.exists():
            continue
        h, w, _, im = b1b.build(it["case"], it["top"], it["left"], stream, mats)
        op_true = MotionBlur(h.float().to(dev), w.float().to(dev), (384, 384),
                             cache_entries=50_000_000, gather_adjoint=False)  # fmt: skip
        y = (op_true.forward(im["X"].to(dev)).cpu() + (im["R3"] - im["R2b"])).float()
        ops = dict(A=op_true, B=MotionBlur(perturb(h).float().to(dev), w.float().to(dev),
                   (384, 384), cache_entries=50_000_000, gather_adjoint=False))  # fmt: skip
        rec = dict(X=im["X"].half(), y=y.half(), h=h, h_pert=perturb(h), w=w)
        for cls in classes:
            op = ops[cls]
            res, _ = restore(y.to(dev), op, dru, op.mask.cpu(), "abc", "box5")
            rec[f"b2_{cls}"] = res.image.cpu()
            conv = all(s.converged for s in res.solves)
            if gdn is not None:
                field = gdn_field(op, (384, 384)).to(dev)
                rec[f"gdn_{cls}"] = gyrodeblur.predict(gdn, y.to(dev), field).cpu()
            print(f"{args.mode.upper()} {it['case']} {cls} converged {conv}", flush=True)
        save(rec, path)
    print("RESTORES_DONE", flush=True)


def stats(args):
    out = Path(args.out)
    crops = json.loads((out / "crops.json").read_text())["crops"]
    first = crops[0]["case"]
    spot = torch.load(out / f"spot_{first}.pt", weights_only=True)["b2_A"]
    mps = torch.load(out / f"{first}.pt", weights_only=True)["b2_A"]
    spot_dev = float((spot - mps).abs().max())
    res = dict(spot_max_abs=spot_dev, spot_ok=spot_dev < 1e-3, crops={})
    if not res["spot_ok"]:
        save(res, out / "validation.json")
        print("STOP spot", spot_dev, flush=True)
        return
    for it in crops:
        d = torch.load(out / f"{it['case']}.pt", weights_only=True)
        x = d["X"].float()
        ops = {c: MotionBlur(d[k].float(), d["w"].float(), (384, 384), cache_entries=0)
               for c, k in (("A", "h"), ("B", "h_pert"))}  # fmt: skip
        support = ops["A"].mask & ops["B"].mask
        corners = tiles(support)
        nulls = {c: null_masks(ops[c], corners, (384, 384), "cpu") for c in ops}
        inter = sum(float((a & b).sum()) for a, b in zip(nulls["A"], nulls["B"], strict=True))
        union = sum(float((a | b).sum()) for a, b in zip(nulls["A"], nulls["B"], strict=True))
        row = dict(mismatch=1 - inter / union if union else 0.0,
                   blur_px=blur_extent(ops["A"], (192, 192), (384, 384)))  # fmt: skip
        for c in ("A", "B"):
            b2 = enc(d[f"b2_{c}"])
            for ref_name, ref in (("gdn", enc(d[f"gdn_{c}"])), ("x_true", enc(x))):
                row[f"{c}_{ref_name}"] = stat(b2 - ref, ref, corners, nulls[c],
                                              seed_of(f"{it['case']}-{c}-{ref_name}"))  # fmt: skip
        res["crops"][it["case"]] = row
        print(f"STATS {it['case']} done", flush=True)
    rows = list(res["crops"].values())
    res["median_mismatch"] = float(np.median([r["mismatch"] for r in rows]))
    res["resolvable"] = res["median_mismatch"] >= 0.3
    att = sum((r["A_x_true"]["S"] or 0) >= S_MIN for r in rows)
    res["attainable"] = att >= 5
    qa = np.median([r["A_gdn"]["Q"] for r in rows])
    qb = np.median([r["B_gdn"]["Q"] for r in rows])
    tau = float(np.sqrt(qa * qb))
    lab = lambda s: (s["S"] or 0) >= S_MIN and s["Q"] < tau  # noqa: E731
    a_ok = sum(lab(r["A_gdn"]) for r in rows)
    b_ok = sum(not lab(r["B_gdn"]) for r in rows)
    res |= dict(
        attainable_count=att,
        tau_Q=tau,
        A_null_band=a_ok,
        B_not=b_ok,
        validated=res["resolvable"] and res["attainable"] and a_ok >= 5 and b_ok >= 5,
    )
    save(res, out / "validation.json")
    print("VALIDATION", "PASS" if res["validated"] else "NOT VALIDATED",
          {k: res[k] for k in ("median_mismatch", "attainable_count", "A_null_band", "B_not")},
          flush=True)  # fmt: skip


def load_png(path):
    arr = np.asarray(Image.open(path).convert("RGB"), np.float64)
    return torch.from_numpy(arr).permute(2, 0, 1) / 255


def real(args):
    out = Path(args.out)
    val = json.loads((out / "validation.json").read_text())
    if not val.get("validated"):
        print("NOT VALIDATED: R20 not read", flush=True)
        return
    tau = val["tau_Q"]
    rows = {}
    for scene in json.loads((S70 / "plan.json").read_text())["scenes"]:
        d = torch.load(S70 / scene / "inputs.pt", weights_only=True)
        shape = tuple(d["y"].shape[-2:])
        op = MotionBlur(d["poses"].float(), d["masses"].float(), shape,
                        mask=d["geometric_support"], cache_entries=0)  # fmt: skip
        corners = tiles(d["geometric_support"])
        nulls = null_masks(op, corners, shape, "cpu")
        ref = load_png(S70 / scene / "gdn_cached.png")
        row = {}
        for arm, p in (("b2", Path(args.g2) / scene / "b2.png"),
                       ("current8", S70 / scene / "eight_tight.png")):  # fmt: skip
            s = stat(load_png(p) - ref, ref, corners, nulls, seed_of(f"{scene}-{arm}"))
            s["null_band"] = (s["S"] or 0) >= S_MIN and s["Q"] < tau
            row[arm] = s
        rows[scene] = row
        print(f"REAL {scene} done", flush=True)
    n = sum(r["b2"]["null_band"] for r in rows.values())
    decision = "filler" if n >= 14 else "not_null_band" if n <= 6 else "mixed"
    save(dict(tau_Q=tau, b2_null_band=n, decision=decision, scenes=rows), out / "real.json")
    print("REAL_TALLY", n, "/", len(rows), decision, flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["synth", "spot", "stats", "real"])
    a.add_argument("--out", required=True)
    a.add_argument("--g2")
    a.add_argument("--device", default="mps")
    args = a.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.mode == "synth":
        run_restores(args, ("A", "B"))
    elif args.mode == "spot":
        run_restores(args, ("A",))
    elif args.mode == "stats":
        stats(args)
    else:
        real(args)


if __name__ == "__main__":
    sys.exit(main())
