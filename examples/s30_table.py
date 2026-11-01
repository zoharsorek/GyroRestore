#!/usr/bin/env python3
"""019 §30 step 2 (learned parameter predictor), data side: per-sample (σ, c) loss tables.

One sample = (case, draw): seeded k ~ U[0, 1.5] and a frozen-range draw from
random.Random("s30-tab-{case}-{draw}") (clean=False), scaled by perturb.scale(p, k) and applied on
the fair field (r27.observed / r27.operator; k = 0 is the S50 evaluation path).

inputs   full frame, no grad, ×4 area-downsampled (180×320), fp16: y in display gamma (3),
         r0 = Hᵀ(H s0 − y) with s0 the stage-1 CG solve at the 1-step early stop (σ 49/255, c 1)
         (3), PSF length in px (1), light_y (1), valid (1); scalars: blind noise σ, the e1 σ_u.
table    the frozen 1-stage pipeline at every (σ, c) node of GRID_SIGMA × GRID_C: L1 vs sharp/255
         (the r27 training loss) and gyroblur PSNR. Default on a seeded 384² crop (crop operator,
         r1_train redraws): the noise σ is the full frame's, and DRUNet's σ_u is the full frame's
         from s0 at the node's σ (r27.scalar_sigma_u; ponytail: s0 is the e1 solve, not the node's
         own, which shifts σ_u slightly at other c; a full-frame solve per node would cost 35×).
         --full: the full frame, exactly gamma_wrap.dpir at every node (held test frames).

    python examples/s30_table.py --split train|held --frames N --draws D --out DIR [--part i/n]
        [--full] [--limit L] [--offset O] [--first-draw F] [--inputs-only]

Every record also stores "gyro" (3×64, the model rates H is built from, resampled over the
window). --inputs-only (RecipeNet data): no table, box None, shards "{split}_inputs_NNN";
--offset skips the table frames. crop_case rebuilds a record's exact crop (gate scoring).
"""

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import r27_refiner as r27  # noqa: E402
from gamma_wrap import FLOOR  # noqa: E402
from head_cache import valid, write  # noqa: E402
from r1_train import crop_homographies  # noqa: E402
from r30_trust import drunet_on, guard, p2_ids  # noqa: E402
from s26_feasibility2 import psf_length  # noqa: E402
from s_fair_eval import SHAPE, light_y, stream  # noqa: E402
from s_solver_check import ROOT  # noqa: E402
from u018_pilot import REDRAWS  # noqa: E402

from gyrorestore import perturb, rsblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.drunet import gamma_denoise, sigma_u_quantiles  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp, schedule  # noqa: E402
from gyrorestore.predictor import GRID_C, GRID_SIGMA  # noqa: E402
from gyrorestore.solver import conjugate_gradient  # noqa: E402

K_MAX, CROP, DOWN, SHARD, HELD_SKIP, GYRO_STEPS = 1.5, 384, 4, 10, 30, 64
assert 49 in GRID_SIGMA and 1.0 in GRID_C  # the step-0 node (1-step early stop)


VAL_SPLIT = Path("reports/s32/val_split.json")  # §32: early stopping / selection only


def val_ids():
    """§32 val ids (examples/s32_val_split.py), checked against their recorded SHA-256."""
    record = json.loads(VAL_SPLIT.read_text())
    blob = json.dumps(sorted(record["val_ids"])).encode()
    assert hashlib.sha256(blob).hexdigest() == record["val_sha256"], "val_split.json changed"
    return record["val_ids"]


def table_ids(split):
    """P2 "train" minus the §32 val ids (sample order), "val" (the §32 val ids), or P2 "held" minus
    held[:30] (in-sample for the §30 oracles)."""
    held = p2_ids("held")
    if split == "held":
        ids = held[HELD_SKIP:]
    else:
        val = val_ids()
        ids = val if split == "val" else [c for c in p2_ids("train") if c not in set(val)]
    assert not set(ids) & (set(p2_ids("fit")) | set(held[:HELD_SKIP]))
    return ids


def draw_of(case, draw):
    """(k, perturbation, crop rng): all from one seeded stream. The §31 alignment error dr is drawn
    AFTER the crop seed: k, every pre-§31 field and the crop are those of the 26-27 Oct shards."""
    rng = random.Random(f"s30-tab-{case}-{draw}")
    k = rng.uniform(0, K_MAX)
    p = perturb.sample(rng, SHAPE[1], SHAPE[0], clean=False)
    crop = np.random.default_rng(rng.getrandbits(63))
    return k, perturb.scale(replace(p, dr=perturb.draw_dr(rng)), k), crop


def node(y, op, support, dru, sigma_n, s, c, s0=None):
    """The frozen 1-stage pipeline at start σ s/255 and uniform data weight c. s0=None: DRUNet's σ_u
    from the solve itself (gamma_wrap.dpir exactly); else the scalar σ_u of s0 at σ s/255."""
    mask = torch.from_numpy(support).to(y.device)[None].expand(3, -1, -1)
    weight = None if c == 1.0 else torch.full_like(y[:1], c)
    if s0 is None:

        def den(x, sig):
            return gamma_denoise(dru, x, sig, sigma_map=False)
    else:
        sigma_u = r27.scalar_sigma_u(s0, s / 255)

        def den(x, _sig):
            return r27.denoise_e1(dru, x[None], sigma_u)[0]

    with torch.no_grad():
        return restore_pnp(y, op.forward, op.adjoint, den, noise_sigma=sigma_n, mask=mask,
                           stages=1, start_sigma=s / 255, data_weight=weight).image  # fmt: skip


@torch.no_grad()
def shifted_solves(y, op, mask, shifts, scales, steps=300, rtol=1e-5, atol=1e-10):
    """All of node()'s CG solves at once. Node n's system divided by its c is
    (HᵀMH + μ_n) x = HᵀMy + μ_n y, μ = ρ/c, started at x = y as restore_pnp does, so every node's
    initial residual is the same Hᵀ M (y − H y): one Krylov space, one H/Hᵀ pair per step for all
    nodes (multi-shift CG, Jegerlehner 1996, hep-lat/9612014). Node n freezes at
    restore_pnp's stop ‖r‖ ≤ max(atol, rtol‖rhs‖) of its unscaled system (residual × c); a node the
    final true-residual check rejects finishes with conjugate_gradient from its iterate (as
    restore_pnp's restart). Returns the N solves."""
    base = min(shifts)
    delta = [mu - base for mu in shifts]

    def apply(x, mu):
        return op.adjoint(op.forward(x) * mask) + mu * x

    hty = op.adjoint(y * mask)
    rhs = [hty + mu * y for mu in shifts]
    thr = [max(atol, rtol * c * float(b.norm())) / c for b, c in zip(rhs, scales, strict=True)]
    r = rhs[0] - apply(y, shifts[0])  # the same for every node
    p, rr = r.clone(), float(r.square().sum())
    xs, ps = [y.clone() for _ in shifts], [r.clone() for _ in shifts]
    zeta, zeta_old = [1.0] * len(shifts), [1.0] * len(shifts)
    alpha_old, beta_old, alive = 1.0, 0.0, [True] * len(shifts)
    for _ in range(steps):  # a frozen node stays frozen (its ζ, x, p are no longer updated)
        alive = [a and abs(z) * rr**0.5 > t for a, z, t in zip(alive, zeta, thr, strict=True)]
        if not any(alive):
            break
        q = apply(p, base)
        alpha = rr / float((p * q).sum())
        zeta_new = list(zeta)
        for i in (i for i, a in enumerate(alive) if a):
            den = alpha * beta_old * (zeta_old[i] - zeta[i]) + zeta_old[i] * alpha_old * (
                1 + delta[i] * alpha
            )
            zeta_new[i] = zeta[i] * zeta_old[i] * alpha_old / den
            xs[i] = xs[i] + (alpha * zeta_new[i] / zeta[i]) * ps[i]
        r = r - alpha * q
        rr_new = float(r.square().sum())
        beta = rr_new / rr
        for i in (i for i, a in enumerate(alive) if a):
            ps[i] = zeta_new[i] * r + beta * (zeta_new[i] / zeta[i]) ** 2 * ps[i]
        p = r + beta * p
        zeta_old = [zn if a else zo for zn, zo, a in zip(zeta, zeta_old, alive, strict=True)]
        zeta = zeta_new
        alpha_old, beta_old, rr = alpha, beta, rr_new
    for i, (mu, b) in enumerate(zip(shifts, rhs, strict=True)):
        if float((b - apply(xs[i], mu)).norm()) > thr[i]:  # round-off: finish as restore_pnp would
            solve = conjugate_gradient(
                lambda x, mu=mu: apply(x, mu), b, initial=xs[i], steps=steps, rtol=rtol,
                atol=atol / scales[i],
            )  # fmt: skip
            xs[i] = solve.image
    return xs


def table(y, op, support, sharp, dru, sigma_n, s0=None, sigmas=GRID_SIGMA, cs=GRID_C):
    """[len(sigmas) × len(cs)] L1 vs sharp/255 and PSNR: node() at every grid node, the CG solves
    shared (shifted_solves), then DRUNet per node."""
    target = torch.from_numpy(sharp).permute(2, 0, 1).float().div(255).to(y.device)
    mask = torch.from_numpy(support).to(y.device)[None].expand(3, -1, -1).to(y.dtype)
    nodes = [(s, c) for s in sigmas for c in cs]
    rho = {s: float(schedule(sigma_n, 1, s / 255)[0][0]) for s in sigmas}
    solves = shifted_solves(y, op, mask, [rho[s] / c for s, c in nodes], [c for _, c in nodes])
    l1, psnr = torch.zeros(len(sigmas), len(cs)), torch.zeros(len(sigmas), len(cs))
    for (s, c), z in zip(nodes, solves, strict=True):
        level = float(schedule(sigma_n, 1, s / 255)[1][0])
        with torch.no_grad():
            if s0 is None:
                x = gamma_denoise(dru, z, level, sigma_map=False)
            else:
                x = r27.denoise_e1(dru, z[None], r27.scalar_sigma_u(s0, s / 255))[0]
        i, j = sigmas.index(s), cs.index(c)
        l1[i, j] = float(F.l1_loss(x, target))
        psnr[i, j] = gyroblur_metrics(x.cpu(), sharp)["psnr_db"]
    return l1, psnr


WIDE_SIGMA = tuple(np.geomspace(5, 255, 25).tolist())  # quantisation check: past the grid both ways
WIDE_C = tuple(np.geomspace(0.02, 1, 15).tolist())  # c ≤ 1: restore_pnp's data_weight range


def quant(y, op, support, sharp, dru, sigma_n, s0, grid_psnr):
    """Grid quantisation check (literature-review flag, 27 Oct): the continuous per-sample PSNR
    optimum, approximated by a 25 × 15 wide grid plus a 9 × 9 refinement between the wide argmax's
    neighbours, vs the best of the 35 GRID nodes."""
    _, wide = table(y, op, support, sharp, dru, sigma_n, s0, WIDE_SIGMA, WIDE_C)
    i, j = divmod(int(wide.argmax()), len(WIDE_C))
    lo_s, hi_s = WIDE_SIGMA[max(i - 1, 0)], WIDE_SIGMA[min(i + 1, len(WIDE_SIGMA) - 1)]
    lo_c, hi_c = WIDE_C[max(j - 1, 0)], WIDE_C[min(j + 1, len(WIDE_C) - 1)]
    fs, fc = (
        tuple(np.geomspace(lo_s, hi_s, 9).tolist()),
        tuple(np.geomspace(lo_c, hi_c, 9).tolist()),
    )
    _, fine = table(y, op, support, sharp, dru, sigma_n, s0, fs, fc)
    a, b = divmod(int(fine.argmax()), len(fc))
    best = max(float(fine.max()), float(wide.max()))
    sigma, c = (
        (fs[a], fc[b]) if float(fine.max()) >= float(wide.max()) else (WIDE_SIGMA[i], WIDE_C[j])
    )
    gi, gj = divmod(int(grid_psnr.argmax()), len(GRID_C))
    return {
        "continuous_psnr": best,
        "continuous_at": (sigma, c),
        "grid_psnr": float(grid_psnr.max()),
        "gap_db": best - float(grid_psnr.max()),
        "grid_argmax_on_edge": gi in (0, len(GRID_SIGMA) - 1) or gj == 0,  # c = 1 is the c cap
        "continuous_outside_grid": not (
            GRID_SIGMA[0] <= sigma <= GRID_SIGMA[-1] and c >= GRID_C[0]
        ),
        "wide_psnr": wide,
    }


def crop_op(op, top, left):
    """The CROP² crop operator at (top, left); ValueError if the motion leaves the crop."""
    hc = crop_homographies(op.homographies.double().cpu(), left, top).float().to(op.weights.device)
    return MotionBlur(hc, op.weights, (CROP, CROP))


def crop_of(op, rng):
    """A seeded CROP² window and its crop operator (r1_train redraws); None if all redraws fail."""
    for _ in range(REDRAWS + 1):
        top, left = int(rng.integers(SHAPE[0] - CROP + 1)), int(rng.integers(SHAPE[1] - CROP + 1))
        try:
            return top, left, crop_op(op, top, left)
        except ValueError:  # the motion left the crop: a new position from the same stream
            continue
    return None


def resample(t, rates, n=GYRO_STEPS):
    """N×3 rates at times t → 3×n float32, linear, over [t[0], t[-1]]."""
    t = np.asarray(t, np.float64)
    q = np.linspace(t[0], t[-1], n)
    return np.stack([np.interp(q, t, np.asarray(rates)[:, a]) for a in range(3)]).astype(np.float32)


def gyro_of(case, p, starts, st, draw):
    """The model (recorded) rates r27.operator builds H from, over the exposure window."""
    t_ns, rates = r27.shifted_rates(st, starts[case - 1], p.t_d)
    return resample(t_ns, r27.model_rates(rates, p, case, draw))


def frame_case(case, draw, dru, starts, st, mats, device, op_fn=None):
    """The full-frame draw; `op_fn(case, p)` replaces r27.operator (e.g. a corrected H′)."""
    k, p, crop_rng = draw_of(case, draw)
    noisy, sharp = r27.observed(case, p, mats)
    op = r27.operator(case, p, starts, st, draw, device) if op_fn is None else op_fn(case, p)
    light = light_y(noisy)
    support = op.mask.cpu().numpy() & ~light
    y = noisy.permute(2, 0, 1).float().contiguous().to(device)
    sigma_n = max(blind_sigma(noisy.numpy(), support), FLOOR)  # == gamma_wrap.dpir's
    _, _, s0, _ = r27.e1_solve(y, op, support, dru)
    return SimpleNamespace(k=k, p=p, rng=crop_rng, sharp=sharp, op=op, light=light,
                           support=support, y=y, sigma_n=sigma_n, s0=s0)  # fmt: skip


def inputs_of(f):
    """×4 maps [y γ, r0 = Hᵀ(H s0 − y), PSF length, light_y, valid], fp16."""
    with torch.no_grad():
        r0 = f.op.adjoint(f.op.forward(f.s0) - f.y)
    shape = tuple(f.y.shape[-2:])
    length = torch.from_numpy(psf_length(f.op.homographies.cpu().double(), shape)).float()
    masks = [torch.from_numpy(f.light)[None].float(), f.op.mask.cpu()[None].float()]
    maps = torch.cat([f.y.clamp(0, 1).cpu() ** (1 / 2.2), r0.cpu(), length[None], *masks])
    return F.avg_pool2d(maps[None], DOWN)[0].half()


def window_of(f, box=None):
    """(y, op, support, sharp, box) of the seeded crop (box None), or of a stored box (a full-frame
    box gives the frame itself); None if no seeded crop fits."""
    if box is not None and tuple(box) == (0, 0, *SHAPE):
        return f.y, f.op, f.support, f.sharp, tuple(box)
    if box is None:
        got = crop_of(f.op, f.rng)
        if got is None:
            return None
        top, left, cop = got
    else:
        top, left = box[:2]
        cop = crop_op(f.op, top, left)
    window = (slice(top, top + CROP), slice(left, left + CROP))
    cs = cop.mask.cpu().numpy() & ~f.light[window]
    yc = f.y[:, window[0], window[1]].contiguous()
    return yc, cop, cs, f.sharp[window], (top, left, CROP, CROP)


def crop_case(case, draw, dru, starts, st, mats, device, op_fn=None, box=None):
    """make_sample's exact crop: (yc, cop, cs, sharp crop, sigma_n, s0, p), None if none fits."""
    f = frame_case(case, draw, dru, starts, st, mats, device, op_fn)
    w = window_of(f, box)
    return None if w is None else (*w[:4], f.sigma_n, f.s0, f.p)


def crop_record(f, yc, cop, cs, sc, box):
    """§32 crop keys: what the joint image path needs to run the pipeline on this crop (≈ 2 MB):
    y (fp16 linear), sharp (uint8), support and light (bool), the crop operator's poses on H, and
    256 quantiles of the full frame's σ_u factor (s0 = the e1 solve, as node(s0=...) uses)."""
    window = (slice(box[0], box[0] + box[2]), slice(box[1], box[1] + box[3]))
    return {
        "y_crop": yc.half().cpu(),
        "sharp_crop": torch.from_numpy(np.ascontiguousarray(sc)),
        "support_crop": torch.from_numpy(cs),
        "light_crop": torch.from_numpy(f.light[window].copy()),
        "crop_homographies": cop.homographies.float().cpu(),
        "crop_weights": cop.weights.float().cpu(),
        "crop_shape": (CROP, CROP),
        "sigma_u_q": sigma_u_quantiles(f.s0).cpu(),
    }


def frame_record(f):
    """§32 task-level run: the whole frame, patches drawn at load time (datasets.frames, ≈ 10 MB):
    y (fp16 linear), sharp (uint8 HWC), light (bool), the frame operator's poses on H, and the σ_u
    quantiles of the e1 solve s0 (as crop_record)."""
    return {
        "y": f.y.half().cpu(),
        "sharp": torch.from_numpy(np.ascontiguousarray(f.sharp)),
        "light": torch.from_numpy(np.ascontiguousarray(f.light)),
        "homographies": f.op.homographies.float().cpu(),
        "weights": f.op.weights.float().cpu(),
        "sigma_u_q": sigma_u_quantiles(f.s0).cpu(),
    }


def tile_record(case, draw, p, sharp, light, sigma_n, count, starts, st, mats):
    """019 §32 GT-side tile loss mask (user 1 Nov; s32_filter_rates "diag"): per 32² frame tile,
    rms/σ_n of y_clean − H′_true x_gt, at the record's true correction on the fixed operator;
    y_clean = the noise-free observation WITHOUT the saturation term; our drawn object's footprint
    (dilated 9 px) and light pixels not counted. Stored once here, never recomputed in training.

    p: the Perturbation; sharp: H×W×3 uint8; light: H×W bool; count: P (the frame operator's).
    Returns: {"tile_rms": fp16 tile map, "tile_operator": hprime.OPERATOR, "tile_commit": sha}.
    """
    import subprocess

    from PIL import Image

    from gyrorestore import hprime
    from gyrorestore.benchmark import K
    from gyrorestore.operator import valid_mask
    from gyrorestore.recipe_head import labels
    from gyrorestore.tiles import residual_tiles

    sat = np.array(Image.open(ROOT / f"train/sat_mask/{case:06d}.png").convert("RGB"), np.float32)
    draw_ = rsblur.sample(np.random.default_rng(case))  # r27.world's draw

    def clean(q):
        world = r27.read_clean(case, q)
        return rsblur.synthesize(world, torch.zeros_like(torch.from_numpy(sat)), draw_, mats,
                                 noise=False).permute(2, 0, 1)  # fmt: skip

    y = clean(p)
    foot = ((y - clean(replace(p, obj={}))).abs().amax(0) > 1e-6).float()
    foot = F.max_pool2d(foot[None, None], 19, 1, 9)[0, 0] > 0
    g = hprime.geometry(case, draw, p, (0, 0), count, starts, st, K)
    h, w = (t.float() for t in hprime.poses(g, labels(asdict(p)).double()))
    x = torch.as_tensor(np.asarray(sharp)).float().permute(2, 0, 1) / 255
    e2 = ((y - MotionBlur(h, w, SHAPE).forward(x)) / sigma_n).square().mean(0)
    counted = valid_mask(h, w, SHAPE) & ~torch.as_tensor(np.asarray(light)) & ~foot
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).parent).stdout.strip()  # fmt: skip
    return {"tile_rms": residual_tiles(e2, counted).half(), "tile_operator": hprime.OPERATOR,
            "tile_commit": commit}  # fmt: skip


def make_sample(case, draw, dru, starts, st, mats, device, full=False, check=False, only=False,
                crops=False, frames=False):  # fmt: skip
    """One record; `only` (--inputs-only): inputs, scalars, gyro and labels, no table; `crops`
    (§32): also the crop itself (crop_record) for training through the pipeline; `frames` (§32
    task-level run): no table, the whole frame (frame_record)."""
    tick, extra = time.perf_counter(), {}
    f = frame_case(case, draw, dru, starts, st, mats, device)
    if frames:
        box, extra = None, frame_record(f)
        extra |= tile_record(case, draw, f.p, f.sharp, f.light, f.sigma_n, len(f.op.weights),
                             starts, st, mats)  # fmt: skip
        only = True  # no table
    elif only:
        box = None
    elif full:
        box = (0, 0, *SHAPE)
        l1, psnr = table(f.y, f.op, f.support, f.sharp, dru, f.sigma_n)
    else:
        w = window_of(f)
        if w is None:
            return None
        yc, cop, cs, sc, box = w
        l1, psnr = table(yc, cop, cs, sc, dru, f.sigma_n, f.s0)
        if check:
            extra = {"quant": quant(yc, cop, cs, sc, dru, f.sigma_n, f.s0, psnr)}
        if crops:
            extra |= crop_record(f, yc, cop, cs, sc, box)
    if not only:
        extra |= {"grid_sigma": GRID_SIGMA, "grid_c": GRID_C, "table_l1": l1, "table_psnr": psnr}
    return extra | {
        "case": case,
        "draw": draw,
        "k": f.k,
        "perturbation": asdict(f.p),
        "inputs": inputs_of(f),
        "gyro": gyro_of(case, f.p, starts, st, draw),
        "sigma_n": f.sigma_n,
        "sigma_u_e1": r27.scalar_sigma_u(f.s0, 49 / 255),
        "box": box,
        "seconds": time.perf_counter() - tick,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split", choices=("train", "val", "held"), required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--first-draw", type=int, default=0, help="draws first..first+D-1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--limit", type=int, default=SHARD, help="smoke: samples per shard")
    parser.add_argument("--quant", action="store_true", help="add the grid quantisation check")
    parser.add_argument("--inputs-only", action="store_true", help="RecipeNet records, no table")
    parser.add_argument(
        "--offset", type=int, default=0, help="first frame (inputs-only past tables)"
    )
    parser.add_argument("--crops", action="store_true", help="§32: store the crops (≈ 2 MB)")
    parser.add_argument(
        "--whole",
        dest="frame_records",
        action="store_true",
        help="§32 task-level run: whole frames, no table, one record per file",
    )
    parser.add_argument("--cases", type=Path, help='json whose "ids" keep only those frames')
    args = parser.parse_args()
    device = torch.device(args.device)
    ids = table_ids(args.split)
    if args.cases is not None:  # e.g. the §32 val monitor subset (split order kept)
        keep = set(json.loads(args.cases.read_text())["ids"])
        ids = [c for c in ids if c in keep]
        assert len(ids) == len(keep), f"{len(keep) - len(ids)} --cases ids not in {args.split}"
    ids = ids[args.offset : args.offset + args.frames]
    assert len(ids) == args.frames, f"only {len(ids)} {args.split} frames from offset {args.offset}"
    work = [(c, d) for c in ids for d in range(args.first_draw, args.first_draw + args.draws)]
    size = 1 if args.frame_records else SHARD  # a frame record is read alone, per patch
    shards = [work[i : i + size] for i in range(0, len(work), size)]
    part, parts = map(int, args.part.split("/"))
    dru = drunet_on(device)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    out = guard(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flags = (
        ("_full", args.full),
        ("_quant", args.quant),
        ("_inputs", args.inputs_only),
        ("_frames", args.frame_records),
    )
    tag = args.split + "".join(name for name, on in flags if on)
    for i in range(part, len(shards), parts):
        path = out / f"{tag}_{i:04d}.pt" if args.frame_records else out / f"{tag}_{i:03d}.pt"
        if valid(path):
            continue
        tick = time.perf_counter()
        rows = [make_sample(c, d, dru, starts, st, mats, device, args.full, args.quant,
                            args.inputs_only, args.crops, args.frame_records)
                for c, d in shards[i][: args.limit]]  # fmt: skip
        rows = [r for r in rows if r is not None]
        write(rows, path)
        per = (time.perf_counter() - tick) / max(len(rows), 1)
        print("SHARD", path.name, len(rows), f"{per:.1f}s/sample", flush=True)
    print("TABLES_DONE", flush=True)


if __name__ == "__main__":
    main()
