#!/usr/bin/env python3
"""019 §71 Phase 0: is first-inversion ringing missing null-band content? (pre-registered c45b955)

The 8 §68 fixed-H crops (clean and σ0.005), the 8-stage schedule's first solve (ρ₁ ≈ 1.56e-4,
rtol 1e-6, cap 1500) with five anchors z: y, 0, smoothed y (σ 2 px), x_true, and the null-band
oracle y + nullband(x_true). Per 64-px tile (stride 32, Hann) the local blur spectrum |H_loc|²
is the DTFT of the operator's own impulse response at the tile centre. Error e = x̂₁ − x_true is
split into the boundary band (within L_max of the support edge), the near-null band
(|H_loc|² < 10ρ; also 1ρ, 100ρ) and the rest. Gate (both 3568 and 3873, clean):
(a) share ≥ 0.5, (b) share ≥ 2× its area expectation, (c) the null-band oracle cuts the flat
Laplacian ghost measure by ≥ 50 % versus z = y. Context: released GyroDeblurNet with the clean
field built from the same poses.

    python examples/s71_phase0.py --out DIR [--device mps] [--cases 3568 3873]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter

sys.path.insert(0, str(Path(__file__).parent))
from s68_controls import NOISE_SIGMA, measures  # noqa: E402

from gyrorestore import gyrodeblur  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import schedule  # noqa: E402
from gyrorestore.solver import conjugate_gradient  # noqa: E402

S68 = Path("../artifacts/fixed-h-stage-comparison-v1")
DRUNET = Path("../weights/drunet_color.pth")
GDN = Path("../weights/gdn_synth_epoch300.pt")
CASES = [2515, 3514, 3568, 3582, 3699, 3873, 3917, 3974]
PRIMARY = (3568, 3873)
KINDS = ("matched_clean", "matched_noise")
TILE, HOP, DTFT = 64, 32, 256
BANDS = (1, 10, 100)  # multiples of ρ₁
ANCHORS = ("y", "zero", "smooth", "oracle", "nullband")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hann():
    w = torch.sin(torch.pi * torch.arange(TILE, dtype=torch.float64) / TILE) ** 2  # periodic
    return w[:, None] * w[None, :]  # sums to 1 at hop TILE/2


def local_spectra(op, centres, shape, device):
    """|H(f)|² at the tile's FFT bins (k/TILE) from the impulse response at each centre."""
    h, w = shape
    out = []
    for cy, cx in centres:
        cy, cx = min(max(cy, 0), h - 1), min(max(cx, 0), w - 1)
        delta = torch.zeros(1, h, w, device=device)
        delta[0, cy, cx] = 1.0
        r = op.forward(delta)[0].cpu().double()
        canvas = torch.zeros(h + DTFT, w + DTFT, dtype=torch.float64)
        canvas[DTFT // 2 : DTFT // 2 + h, DTFT // 2 : DTFT // 2 + w] = r
        win = canvas[cy : cy + DTFT, cx : cx + DTFT]  # centred on (cy, cx)
        spec = torch.fft.fft2(torch.fft.ifftshift(win)).abs().square()
        out.append(spec[:: DTFT // TILE, :: DTFT // TILE])
    return torch.stack(out)  # T × TILE × TILE


def blur_extent(op, centre, shape):
    """Maximum displacement span (px) of the poses at a point."""
    p = torch.tensor([centre[1], centre[0], 1.0], dtype=op.homographies.dtype)
    q = op.homographies.cpu() @ p
    q = q[:, :2] / q[:, 2:]
    return float((q.max(0).values - q.min(0).values).norm())


def tile_grid(lo, hi):
    return list(range(lo, hi - TILE + 1, HOP))


def nullband(image, op, rho, shape, device):
    """WOLA projection of an image onto each tile's |H_loc|² < 10ρ band (Hann sums to 1)."""
    h, w = shape
    pad = torch.nn.functional.pad(image.double()[None], (HOP,) * 4, mode="reflect")[0]
    starts_y, starts_x = tile_grid(0, h + 2 * HOP), tile_grid(0, w + 2 * HOP)
    centres = [(y - HOP + TILE // 2, x - HOP + TILE // 2) for y in starts_y for x in starts_x]
    spectra = local_spectra(op, centres, shape, device)
    out = torch.zeros_like(pad)
    win = hann()
    for (y, x), spec in zip(((y, x) for y in starts_y for x in starts_x), spectra, strict=True):
        band = spec < 10 * rho
        tile = torch.fft.fft2(pad[:, y : y + TILE, x : x + TILE] * win)
        out[:, y : y + TILE, x : x + TILE] += torch.fft.ifft2(tile * band).real
    return out[:, HOP:-HOP, HOP:-HOP].float()


def decompose(error, score, support, op, rho, shape, device):
    """Boundary + near-null error share and its area expectation, central192 tiles."""
    h, w = shape
    starts = tile_grid(96, 288)  # tiles fully inside central192
    centres = [(y + TILE // 2, x + TILE // 2) for y in starts for x in starts]
    l_max = max(blur_extent(op, c, shape) for c in centres)
    dist = torch.from_numpy(distance_transform_edt(support.numpy()))
    boundary = score & (dist <= l_max)
    interior = score & ~boundary
    e = error.double()
    e_b = float(e[:, boundary].square().sum())
    e_nb = float(e[:, interior].square().sum())
    f_b = float(boundary.sum() / score.sum())
    spectra = local_spectra(op, centres, shape, device)
    win, masked = hann(), e * interior
    rows = {}
    for k in BANDS:
        band_e = total_e = area_w = 0.0
        for (y, x), spec in zip(((y, x) for y in starts for x in starts), spectra, strict=True):
            t = torch.fft.fft2(masked[:, y : y + TILE, x : x + TILE] * win).abs().square().sum(0)
            band = spec < k * rho
            band_e += float(t[band].sum())
            total_e += float(t.sum())
            area_w += float(band.double().mean()) * float(t.sum())
        r = band_e / total_e if total_e else 0.0
        a = area_w / total_e if total_e else 0.0
        share = (e_b + r * e_nb) / (e_b + e_nb)
        expect = f_b + (1 - f_b) * a
        rows[f"{k}rho"] = dict(spectral_ratio=r, area=a, share=share, expectation=expect,
                               enrichment=share / expect if expect else None)  # fmt: skip
    return dict(l_max_px=l_max, boundary_fraction=f_b, boundary_energy_share=e_b / (e_b + e_nb),
                bands=rows)  # fmt: skip


def gdn_field(op, shape):
    """GyroDeblurNet's 16-channel field from 9 equally spaced poses of the same exposure."""
    poses = torch.linalg.inv(op.homographies.cpu().double())  # GDN maps the other way (checked)
    idx = torch.linspace(0, len(poses) - 1, 9).round().long()
    h, w = shape
    ys, xs = torch.meshgrid(torch.arange(0, h, 2.0, dtype=torch.float64),
                            torch.arange(0, w, 2.0, dtype=torch.float64),
                            indexing="ij")  # fmt: skip
    src = torch.stack([xs, ys, torch.ones_like(xs)], -1)
    moved = torch.einsum("kij,hwj->khwi", poses[idx], src)
    pts = moved[..., :2] / moved[..., 2:]
    return torch.cat([pts[i + 1] - pts[i] for i in range(8)], -1).permute(2, 0, 1).float()


def run_case(case, dev, dru, gdn, out):
    inputs = torch.load(S68 / str(case) / "inputs.pt", weights_only=True)
    opr = inputs["operator"]
    shape = tuple(opr["shape"])
    op = MotionBlur(opr["poses"].to(dev), opr["masses"].to(dev), shape, mask=opr["support"].to(dev),
                    cache_entries=50_000_000, gather_adjoint=False)  # fmt: skip
    x_true, scopes, support = inputs["X"], inputs["scopes"], opr["support"]
    rhos, levels = schedule(NOISE_SIGMA, 8, 49 / 255)
    rho, sigma = float(rhos[0]), float(levels[0])
    valid = op.mask[None].expand(3, *shape)
    nb = nullband(x_true, op, rho, shape, dev)
    field = gdn_field(op, shape)
    rec = dict(case=case, rho1=rho, sigma1=sigma, nullband_rms=float(nb.square().mean().sqrt()))
    for kind in KINDS:
        y = inputs["observations"][kind].to(dev)
        anchors = dict(y=y, zero=torch.zeros_like(y),
                       smooth=torch.from_numpy(gaussian_filter(y.cpu().numpy(), (0, 2, 2))).to(dev),
                       oracle=x_true.to(dev), nullband=y + nb.to(dev))  # fmt: skip
        rhs = op.adjoint(y * valid)
        rows, tensors = {}, {}
        for name in ANCHORS:
            z = anchors[name]
            sol = conjugate_gradient(lambda x: op.adjoint(op.forward(x) * valid) + rho * x,
                                     rhs + rho * z, initial=z, steps=1500, rtol=1e-6)  # fmt: skip
            den = gamma_denoise(dru, sol.image, sigma, sigma_map=False)
            rows[name] = dict(cg_iterations=sol.iterations, cg_converged=sol.converged,
                              solved=measures(sol.image.cpu(), x_true, scopes),
                              denoised=measures(den.cpu(), x_true, scopes))  # fmt: skip
            tensors[name] = dict(solved=sol.image.cpu(), denoised=den.cpu())
            if name == "y":
                rows[name]["decomposition"] = decompose(sol.image.cpu() - x_true,
                                                        scopes["score"], support, op, rho,
                                                        shape, dev)  # fmt: skip
        g = gyrodeblur.predict(gdn, y.float(), field.to(dev)).cpu()
        rows["gdn_clean_field"] = dict(output=measures(g, x_true, scopes))
        tensors["gdn_clean_field"] = g
        rec[kind] = rows
        path = out / f"{case}_{kind}.pt"
        torch.save(tensors, path)
        Path(f"{path}.sha256").write_text(sha256(path) + "\n")
        print(f"CASE {case} {kind} done", flush=True)
    return rec


def gate(recs):
    def flat(r, kind, name):
        return r[kind][name]["solved"]["flat"]["laplacian_error_rms"]

    out = {}
    for r in recs:
        if r["case"] not in PRIMARY:
            continue
        d = r["matched_clean"]["y"]["decomposition"]["bands"]["10rho"]
        cut = 1 - flat(r, "matched_clean", "nullband") / flat(r, "matched_clean", "y")
        out[r["case"]] = dict(a_share=d["share"], a=d["share"] >= 0.5,
                              b_enrichment=d["enrichment"], b=d["share"] >= 2 * d["expectation"],
                              c_ghost_cut=cut, c=cut >= 0.5)  # fmt: skip
        noisy = r["matched_noise"]["y"]["decomposition"]["bands"]["1rho"]["spectral_ratio"]
        clean = r["matched_clean"]["y"]["decomposition"]["bands"]["1rho"]["spectral_ratio"]
        out[r["case"]]["amplification_1rho_noisy_minus_clean"] = noisy - clean
    confirmed = len(out) == 2 and all(v["a"] and v["b"] and v["c"] for v in out.values())
    return dict(per_case=out, mechanism_confirmed=confirmed)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--cases", type=int, nargs="*", default=CASES)
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    gdn = gyrodeblur.load_network(GDN, device=args.device)
    recs = [run_case(c, dev, dru, gdn, out) for c in args.cases]
    summary = dict(commit_preregistration="c45b955", device=str(dev), gdn_sha256=sha256(GDN),
                   s68_plan_sha256=sha256(S68 / "plan.json"), gate=gate(recs),
                   cases=recs)  # fmt: skip
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=1) + "\n")
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")
    print("GATE", json.dumps(summary["gate"]), flush=True)
    print("PHASE0_DONE", flush=True)


if __name__ == "__main__":
    np.seterr(all="raise")
    sys.exit(main())
