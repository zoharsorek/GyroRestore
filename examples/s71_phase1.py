#!/usr/bin/env python3
"""019 §71 Phase 1 (pre-registered c745a5f): replace stage 1 of the tight 8-stage DPIR.

  baseline  the standard stage 1 (must reproduce §69's saved tight final)
  1A        hyper-Laplacian (α = 2/3) first solve by half-quadratic splitting (Krishnan & Fergus
            2009): β from 1, ×2√2 while β < 256 (6 outer); exact w-step (the quartic's roots);
            x-step CG on (λHᵀMH + β∇ᵀ∇)x = λHᵀMy + β∇ᵀw; λ = 2000 (gated), 500 (descriptive)
  1D        null-aware roll-off of the standard x̂₁ per 160-px tile (Hann, stride 80, WOLA):
            W = 1 at |H|² ≥ 100ρ₁, 0.1 at ≤ ρ₁, raised cosine in log|H|²; the attenuated part is
            replaced by y's band (nothing invented)

Stages 2–8 are the §69 tight stages unchanged. Gates on the 8-stage final vs the baseline.

    python examples/s71_phase1.py --out DIR [--device mps] [--cases ...]
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from s68_controls import NOISE_SIGMA, measures  # noqa: E402

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import schedule  # noqa: E402
from gyrorestore.solver import conjugate_gradient  # noqa: E402

S68 = Path("../artifacts/fixed-h-stage-comparison-v1")
S69 = Path("../artifacts/fixed-h-regularization-v1")
DRUNET = Path("../weights/drunet_color.pth")
CASES = [2515, 3514, 3568, 3582, 3699, 3873, 3917, 3974]
PRIMARY = (3568, 3873)
KINDS = ("matched_clean", "matched_noise")
TILE, HOP, DTFT = 160, 80, 320
ALPHA, BETA0, BETA_INC, BETA_MAX = 2 / 3, 1.0, 2 * math.sqrt(2), 256.0  # K&F 2009 §3
CG = dict(steps=1500, rtol=1e-6)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- finite differences (forward, zero flux at the far edge) and their adjoint ----
def grad(x):
    gx = torch.zeros_like(x)
    gy = torch.zeros_like(x)
    gx[..., :, :-1] = x[..., :, 1:] - x[..., :, :-1]
    gy[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
    return gx, gy


def grad_t(gx, gy):
    out = torch.zeros_like(gx)
    out[..., :, :-1] -= gx[..., :, :-1]
    out[..., :, 1:] += gx[..., :, :-1]
    out[..., :-1, :] -= gy[..., :-1, :]
    out[..., 1:, :] += gy[..., :-1, :]
    return out


def w_step(v, beta):
    """argmin_w |w|^(2/3) + β/2 (w − v)², exactly: the real roots of K&F's quartic
    w⁴ − 3v w³ + 3v² w² − v³ w + 8/(27β³) = 0 (w between 0 and v), against w = 0."""
    flat = v.reshape(-1).cpu().double()
    a = torch.abs(flat)
    c = 8 / (27 * beta**3)
    comp = torch.zeros(len(a), 4, 4, dtype=torch.float64)  # companion of the quartic in |v|
    comp[:, 1:, :3] = torch.eye(3, dtype=torch.float64)
    comp[:, 0, 0], comp[:, 0, 1], comp[:, 0, 2], comp[:, 0, 3] = 3 * a, -3 * a**2, a**3, -c
    roots = torch.linalg.eigvals(comp)
    real = roots.real
    ok = (roots.imag.abs() < 1e-8) & (real > 0) & (real < a[:, None])
    cand = torch.where(ok, real, torch.zeros_like(real))
    cost = cand.abs() ** ALPHA + beta / 2 * (cand - a[:, None]) ** 2
    cost = torch.where(ok, cost, torch.full_like(cost, float("inf")))
    best = cost.min(1)
    zero_cost = beta / 2 * a**2
    w = torch.where(best.values < zero_cost, cand.gather(1, best.indices[:, None])[:, 0], 0.0)
    return (torch.sign(flat) * w).reshape(v.shape).to(v)


def hyper_laplacian(op, y, valid, lam):
    x, beta, iters = y.clone(), BETA0, []
    rhs_data = lam * op.adjoint(y * valid)
    while beta < BETA_MAX:  # 6 outer iterations
        gx, gy = grad(x)
        wx, wy = w_step(gx, beta), w_step(gy, beta)
        sol = conjugate_gradient(
            lambda u, b=beta: lam * op.adjoint(op.forward(u) * valid) + b * grad_t(*grad(u)),
            rhs_data + beta * grad_t(wx, wy), initial=x, **CG)  # fmt: skip
        x = sol.image
        iters.append(dict(beta=beta, cg_iterations=sol.iterations, converged=sol.converged))
        beta *= BETA_INC
    return x, iters


# ---- 1D: per-tile local spectra and the roll-off ----
def hann():
    w = torch.sin(torch.pi * torch.arange(TILE, dtype=torch.float64) / TILE) ** 2
    return w[:, None] * w[None, :]


def local_spectrum(op, cy, cx, shape, device):
    h, w = shape
    cy, cx = min(max(cy, 0), h - 1), min(max(cx, 0), w - 1)
    delta = torch.zeros(1, h, w, device=device)
    delta[0, cy, cx] = 1.0
    r = op.forward(delta)[0].cpu().double()
    canvas = torch.zeros(h + DTFT, w + DTFT, dtype=torch.float64)
    canvas[DTFT // 2 : DTFT // 2 + h, DTFT // 2 : DTFT // 2 + w] = r
    win = canvas[cy : cy + DTFT, cx : cx + DTFT]
    spec = torch.fft.fft2(torch.fft.ifftshift(win)).abs().square()
    return spec[:: DTFT // TILE, :: DTFT // TILE]


def rolloff(spec, rho):
    t = (torch.log10(spec.clamp_min(1e-30) / rho) / 2).clamp(0, 1)
    return 0.1 + 0.9 * (0.5 - 0.5 * torch.cos(torch.pi * t))


def null_rolloff(x, y, op, rho, shape, device, attenuate=False):
    h, w = shape
    ey, ex = (-(h + 2 * HOP - TILE)) % HOP, (-(w + 2 * HOP - TILE)) % HOP  # full WOLA coverage
    pad = [torch.nn.functional.pad(v.cpu().double()[None], (HOP, HOP + ex, HOP, HOP + ey),
                                   mode="reflect")[0] for v in (x, y)]  # fmt: skip
    out = torch.zeros_like(pad[0])
    win = hann()
    for ty in range(0, pad[0].shape[1] - TILE + 1, HOP):
        for tx in range(0, pad[0].shape[2] - TILE + 1, HOP):
            spec = local_spectrum(op, ty - HOP + TILE // 2, tx - HOP + TILE // 2, shape, device)
            wt = rolloff(spec, rho)
            fx, fy = (torch.fft.fft2(v[:, ty : ty + TILE, tx : tx + TILE] * win) for v in pad)
            mixed = wt * fx if attenuate else wt * fx + (1 - wt) * fy
            out[:, ty : ty + TILE, tx : tx + TILE] += torch.fft.ifft2(mixed).real
    return out[:, HOP : HOP + h, HOP : HOP + w].to(x)


# ---- the 8-stage loop with a replaceable stage 1 ----
def dpir(op, y, valid, dru, stage1=None):
    rhos, levels = schedule(NOISE_SIGMA, 8, 49 / 255)
    rhs = op.adjoint(y * valid)
    image, stages, extra = y.clone(), [], {}
    for k, (rho, sigma) in enumerate(zip(rhos, levels, strict=True)):
        rho = float(rho)
        if k == 0 and stage1 is not None:
            solved, extra = stage1(rho)
            conv = extra.get("converged", True)
        else:
            sol = conjugate_gradient(lambda u, r=rho: op.adjoint(op.forward(u) * valid) + r * u,
                                     rhs + rho * image, initial=image, **CG)  # fmt: skip
            solved, conv = sol.image, sol.converged
            if k == 0:
                extra = dict(standard=sol.image)
        image = gamma_denoise(dru, solved, float(sigma), sigma_map=False)
        stages.append(dict(solved=solved.cpu(), denoised=image.cpu(), converged=bool(conv)))
    return image, stages, extra


def run_case(case, dev, dru, out):
    inputs = torch.load(S68 / str(case) / "inputs.pt", weights_only=True)
    opr = inputs["operator"]
    shape = tuple(opr["shape"])
    op = MotionBlur(opr["poses"].to(dev), opr["masses"].to(dev), shape, mask=opr["support"].to(dev),
                    cache_entries=50_000_000, gather_adjoint=False)  # fmt: skip
    x_true, scopes = inputs["X"], inputs["scopes"]
    valid = op.mask[None].expand(3, *shape)
    rec = dict(case=case)
    for kind in KINDS:
        y = inputs["observations"][kind].to(dev)
        rows, tensors = {}, {}
        base, stages, extra = dpir(op, y, valid, dru)
        ref = torch.load(S69 / str(case) / f"{kind}_tight.pt", weights_only=True)["output"] \
            if (S69 / str(case) / f"{kind}_tight.pt").exists() else None  # fmt: skip
        standard = extra["standard"]

        def arm_1a(rho, lam, y=y):
            x, iters = hyper_laplacian(op, y, valid, lam)
            return x, dict(converged=all(i["converged"] for i in iters), outer=iters)

        def arm_1d(rho, attenuate=False, y=y, standard=standard):
            x = null_rolloff(standard, y, op, rho, shape, dev, attenuate)
            return x, dict(converged=True)

        arms = {"baseline": (base, stages, {}),
                "1A_lam2000": dpir(op, y, valid, dru, lambda r: arm_1a(r, 2000.0)),
                "1A_lam500": dpir(op, y, valid, dru, lambda r: arm_1a(r, 500.0)),
        "1A_lam8000": dpir(op, y, valid, dru, lambda r: arm_1a(r, 8000.0)),
                "1D_rolloff": dpir(op, y, valid, dru, arm_1d),
                "1D_attenuate": dpir(op, y, valid, dru, lambda r: arm_1d(r, True))}  # fmt: skip
        for name, (final, st, ex) in arms.items():
            rows[name] = dict(
                final=measures(final.cpu(), x_true, scopes),
                stage1_solved=measures(st[0]["solved"], x_true, scopes),
                stage1_denoised=measures(st[0]["denoised"], x_true, scopes),
                stages=[measures(s["denoised"], x_true, scopes)["score"]["psnr_unclipped"]
                        for s in st],
                all_converged=all(s["converged"] for s in st),
                outer=ex.get("outer"),
            )  # fmt: skip
            tensors[name] = dict(final=final.cpu(), stage1=st[0]["solved"])
        if ref is not None:
            rows["baseline"]["vs_s69_tight_max_abs"] = float((base.cpu() - ref).abs().max())
        rec[kind] = rows
        path = out / f"{case}_{kind}.pt"
        torch.save(tensors, path)
        Path(f"{path}.sha256").write_text(sha256(path) + "\n")
        print(f"CASE {case} {kind} done", flush=True)
    return rec


def gate(recs, arm):
    psnr_ok, ghost_target, ghost_else, conv = True, {}, True, True
    for r in recs:
        for kind in KINDS:
            b, a = r[kind]["baseline"]["final"], r[kind][arm]["final"]
            conv &= r[kind][arm]["all_converged"]
            psnr_ok &= a["score"]["psnr_unclipped"] >= b["score"]["psnr_unclipped"] - 0.3
            ratio = a["flat"]["laplacian_error_rms"] / b["flat"]["laplacian_error_rms"]
            if r["case"] in PRIMARY:
                ghost_target[f"{r['case']}_{kind}"] = 1 - ratio
            else:
                ghost_else &= ratio <= 1.05
    target_ok = len(ghost_target) == 4 and all(v >= 0.10 for v in ghost_target.values())
    return dict(converged=conv, psnr_guard=psnr_ok, ghost_reduction=ghost_target,
                ghost_target=target_ok, ghost_elsewhere=ghost_else,
                numerical_pass=conv and psnr_ok and target_ok and ghost_else)  # fmt: skip


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--device", default="mps")
    a.add_argument("--cases", type=int, nargs="*", default=CASES)
    args = a.parse_args()
    out, dev = Path(args.out), torch.device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=dev)
    recs = [run_case(c, dev, dru, out) for c in args.cases]
    summary = dict(commit_preregistration="c745a5f", device=str(dev),
                   gates={arm: gate(recs, arm) for arm in ("1A_lam2000", "1D_rolloff")},
                   cases=recs)  # fmt: skip
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=1) + "\n")
    Path(f"{path}.sha256").write_text(sha256(path) + "\n")
    print("GATES", json.dumps(summary["gates"]), flush=True)
    print("PHASE1_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
