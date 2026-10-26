#!/usr/bin/env python3
"""019 §20 (amended 21 Oct): gamma wrap for the frozen DRUNet under DPIR, own path, light_y.

Arms: gB = gamma wrap, scalar σ_u (mean of the Jacobian map); gC = gamma wrap, per-pixel σ_u map.
The current (linear) arm is NOT rerun: it is read from §19b's rows on the same ids/scenes.
Also logs, per stage, the fraction of denoiser inputs outside [0, 1] (amendment 7).

    python examples/gamma_wrap.py r --out ROWS.jsonl                 # R20, pretrained
    python examples/gamma_wrap.py s --s-rows S19B_ROWS --out ROWS.jsonl  # §19b's done S ids
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from monitor_cache import smoke_dev  # noqa: E402
from r_factorial import AXES, support_of  # noqa: E402
from r_gyroblur_real import FLOOR  # noqa: E402
from s_fair_eval import SHAPE, converted, fair_field, light_y, stream, window  # noqa: E402
from s_solver_check import DRUNET, ROOT, a_drunet  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.drunet import (  # noqa: E402
    COLOR_CHECKPOINT_SHA256,
    GAMMA,
    GAMMA_EPS,
    GAMMA_SIGMA_CAP,
    denoise,
    gamma_denoise,
    load_drunet,
)
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

# sigma_map (None = linear, no wrap), optionally with §22 out-of-range pass-through
ARMS = {
    "lin": None,
    "gB": False,
    "gC": True,
    "gBh": (False, "high"),
    "gBb": (False, "both"),
    "s2a": (False, "high"),
    "t5": (False, "high"),
    "gt5": False,  # §26 candidate: gB + T5 weight (r_t1.s2_terms)
    "e1": False,  # §29 early stop: gB, one stage (r_t1.s2_terms → stages=1)
    "e1s": False,  # §30 σ-only: one stage at σ 15 (r_t1.s2_terms)
    "u1": False,  # §30 uniform weight: one stage at σ 25, w ≡ 0.35 (r_t1.s2_terms)
    "w1": False,  # §30: gB, trust weight + one stage at σ* (r_t1.s2_terms → r30_trust.w1_terms)
}  # §26: + r_t1.s2_terms


def dpir(y, op, support, dru, sigma_map, oracle=None, sigma_scale=1.0, **pnp):
    """`oracle` = (gt, space, kind): σ from (solve − gt) instead of the DPIR schedule (D/E).
    `sigma_scale` multiplies the floor3 σ (019 §24 T4 control); `pnp` goes to restore_pnp (§25)."""
    m = torch.from_numpy(support).to(y.device)[None].expand(3, -1, -1)
    sigma = max(blind_sigma(y.permute(1, 2, 0).cpu().numpy(), support), FLOOR) * sigma_scale
    outside = []

    def den(x, s):
        outside.append([float((x < 0).float().mean()), float((x > 1).float().mean())])
        if oracle is not None:
            return oracle_denoise(dru, x, *oracle)
        if sigma_map is None:
            return denoise(dru, x, s)
        if isinstance(sigma_map, tuple):
            return gamma_denoise(dru, x, s, sigma_map=sigma_map[0], passthrough=sigma_map[1])
        return gamma_denoise(dru, x, s, sigma_map=sigma_map)

    tick = time.perf_counter()
    with torch.no_grad():
        out = restore_pnp(y, op.forward, op.adjoint, den, noise_sigma=sigma, mask=m, **pnp).image
    torch.mps.synchronize() if out.is_mps else None
    return out, {"seconds": time.perf_counter() - tick, "outside01": outside}


ORACLE_STD = 5  # px, Gaussian smoothing of the squared error (FWHM ≈ 12 px; fixed before output)
ORACLE_FLOOR = 0.5 / 255


def smooth(e2):
    r = 3 * ORACLE_STD
    k = torch.exp(
        -(torch.arange(-r, r + 1, device=e2.device, dtype=e2.dtype) ** 2) / (2 * ORACLE_STD**2)
    )
    k = k / k.sum()
    e2 = F.conv2d(F.pad(e2[None], (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(e2, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))[0]


def oracle_denoise(dru, x, gt, space, kind):
    """019 §20 D (kind 'map': smoothed local RMS) / E (kind 'scalar': global RMS) of the stage
    error vs gt; space 'lin' denoises x as is, 'gam' in display gamma (as gamma_denoise)."""
    if space == "gam":
        u, g = x.clamp(min=GAMMA_EPS) ** (1 / GAMMA), gt.clamp(min=0) ** (1 / GAMMA)
    else:
        u, g = x, gt
    e2 = (u - g).square().mean(0, keepdim=True)
    smap = smooth(e2).sqrt() if kind == "map" else e2.mean().sqrt().expand_as(e2)
    smap = smap.clamp(ORACLE_FLOOR, GAMMA_SIGMA_CAP)
    height, width = x.shape[-2:]
    pad = (0, -width % 8, 0, -height % 8)
    inp = torch.cat(
        (F.pad(u[None], pad, mode="replicate"), F.pad(smap[None], pad, mode="replicate")), 1
    )
    out = dru(inp)[0, :, :height, :width]
    return out.clamp(min=0) ** GAMMA if space == "gam" else out


def blend(pre, a, alpha):
    """019 §21 WiSE-FT: DRUNet_α = (1 − α)·pretrained + α·A (A = s13A's prior)."""
    out = copy.deepcopy(pre)
    sa = a.state_dict()
    out.load_state_dict({k: (1 - alpha) * v + alpha * sa[k] for k, v in pre.state_dict().items()})
    return out


def prior_bank(names, device):
    """'pre', 'a', or 'alpha<α>' (e.g. alpha0.25)."""
    pre = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    a = a_drunet(device) if any(n != "pre" for n in names) else None
    return {n: pre if n == "pre" else a if n == "a" else blend(pre, a, float(n[5:])) for n in names}


def done(path, key):
    return {json.loads(x)[key] for x in path.read_text().splitlines()} if path.exists() else set()


def write(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("ROW", json.dumps(row), flush=True)


def run_r(args, device):
    from r_eval import SHAPE as R_SHAPE
    from r_eval import SPLITS, nr_metrics, reblur_rms
    from r_eval import operator as b6_operator
    from r_gyroblur_real import encode, load
    from r_gyroblur_real import operator as own_operator

    priors = prior_bank(args.priors, device)
    metrics = nr_metrics(torch.device("cpu"))
    skip = done(args.out, "scene")
    for scene in json.loads(SPLITS.read_text())["monitor"]:
        if scene in skip:
            continue
        meta, y = load(Path("data/GyroBlur-Real-prep"), scene, device)
        b6op = b6_operator(meta, "unshift", device)
        own = own_operator(meta, AXES, R_SHAPE, device)[0]
        common = torch.from_numpy(support_of(b6op, y, "light_y")).to(device)[None].expand(3, -1, -1)
        support = support_of(own, y, "light_y")
        row = {"scene": scene}
        for prior, name in ((p, n) for p in args.priors for n in args.arms):
            out, info = dpir(y, own, support, priors[prior], ARMS[name])
            t = torch.from_numpy(encode(out)).permute(2, 0, 1)[None].float().div(255)
            with torch.no_grad():
                scores = {m: float(f(t)) for m, f in metrics.items()}
            key = f"own|dpir|light_y|{name}" + ("" if prior == "pre" else f"|{prior}")
            row[key] = scores | {"reblur_common": reblur_rms(b6op, out, y, common)} | info
        write(args.out, row)


def run_s(args, device):
    priors = prior_bank(args.priors, device)
    ids = [json.loads(x)["case"] for x in Path(args.s_rows).read_text().splitlines()]
    if args.all50:
        ids = smoke_dev(50)
    elif args.rest50:  # §20 confirmation: the smoke-dev ids NOT in --s-rows
        ids = [c for c in smoke_dev(50) if c not in set(ids)]
    skip = done(args.out, "case")
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    for case in ids:
        if case in skip:
            continue
        observed, reference, _, _, _ = u018_pilot.dev_case(ROOT, case, starts, st, mats)
        h, w = converted(fair_field(case, *window(case, starts, st))[0], "unshift")
        op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE)
        support = op.mask.cpu().numpy() & ~light_y(observed)
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        row = {"case": case}
        gt = torch.from_numpy(reference).permute(2, 0, 1).float().div(255).contiguous().to(device)
        for prior in args.priors:
            arms = (
                {f"{k}_{sp}": (gt, sp, kind) for k, kind in (("D", "map"), ("E", "scalar"))
                 for sp in ("lin", "gam")}
                if args.oracle else {name: ARMS[name] for name in args.arms}
            )  # fmt: skip
            for name, arm in arms.items():
                if args.oracle:
                    out, info = dpir(y, op, support, priors[prior], False, oracle=arm)
                else:
                    from r_t1 import s2_terms  # lazy: r_t1 imports this module

                    out, info = dpir(y, op, support, priors[prior], arm, **s2_terms(name, y, op))
                row[f"{prior}_dpir_{name}"] = gyroblur_metrics(out.cpu(), reference) | info
                if case in args.save_ids:  # S convention: clip, ×255, truncate (no gamma)
                    pixels = (out.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                    Image.fromarray(pixels).save(args.save_dir / f"{case}_{prior}_{name}.png")
        if case in args.save_ids:
            Image.fromarray(reference).save(args.save_dir / f"{case}_sharp.png")
            y8 = (observed.clamp(0, 1) * 255).to(torch.uint8).numpy()
            Image.fromarray(y8).save(args.save_dir / f"{case}_y.png")
        write(args.out, row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("s", "r"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--s-rows", type=Path)
    parser.add_argument("--priors", nargs="+", default=["pre", "a"], help="pre | a | alpha<α>")
    parser.add_argument("--save-ids", type=int, nargs="*", default=[], help="S ids to save as PNG")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--all50", action="store_true", help="§21: all 50 smoke-dev ids")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--arms", nargs="+", default=["gB", "gC"], choices=list(ARMS))
    parser.add_argument("--rest50", action="store_true", help="smoke-dev ids not in --s-rows")
    parser.add_argument("--oracle", action="store_true", help="§20 D/E oracle σ arms (S only)")
    args = parser.parse_args()
    device = torch.device(args.device)
    (run_s if args.mode == "s" else run_r)(args, device)


if __name__ == "__main__":
    main()
