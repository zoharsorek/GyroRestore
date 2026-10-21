#!/usr/bin/env python3
"""019 §20 (amended 21 Oct): gamma wrap for the frozen DRUNet under DPIR, own path, light_y.

Arms: gB = gamma wrap, scalar σ_u (mean of the Jacobian map); gC = gamma wrap, per-pixel σ_u map.
The current (linear) arm is NOT rerun: it is read from §19b's rows on the same ids/scenes.
Also logs, per stage, the fraction of denoiser inputs outside [0, 1] (amendment 7).

    python examples/gamma_wrap.py r --out ROWS.jsonl                 # R20, pretrained
    python examples/gamma_wrap.py s --s-rows S19B_ROWS --out ROWS.jsonl  # §19b's done S ids
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from r_factorial import AXES, support_of  # noqa: E402
from r_gyroblur_real import FLOOR  # noqa: E402
from s_fair_eval import SHAPE, converted, fair_field, light_y, stream, window  # noqa: E402
from s_solver_check import DRUNET, ROOT, a_drunet  # noqa: E402

from gyrorestore import rsblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, gamma_denoise, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

ARMS = {"gB": False, "gC": True}  # sigma_map


def dpir(y, op, support, dru, sigma_map):
    m = torch.from_numpy(support).to(y.device)[None].expand(3, -1, -1)
    sigma = max(blind_sigma(y.permute(1, 2, 0).cpu().numpy(), support), FLOOR)
    outside = []

    def den(x, s):
        outside.append(float(((x < 0) | (x > 1)).float().mean()))
        return gamma_denoise(dru, x, s, sigma_map=sigma_map)

    tick = time.perf_counter()
    with torch.no_grad():
        out = restore_pnp(y, op.forward, op.adjoint, den, noise_sigma=sigma, mask=m).image
    torch.mps.synchronize() if out.is_mps else None
    return out, {"seconds": time.perf_counter() - tick, "outside01": outside}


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

    pre = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    metrics = nr_metrics(torch.device("cpu"))
    skip = done(args.out, "scene")
    for scene in json.loads(SPLITS.read_text())["monitor"]:
        if scene in skip:
            continue
        meta, y = load(Path("data/GyroBlur-Real-prep"), scene, device)
        b6op, own = b6_operator(meta, "unshift", device), own_operator(meta, AXES, R_SHAPE, device)[0]
        common = torch.from_numpy(support_of(b6op, y, "light_y")).to(device)[None].expand(3, -1, -1)
        support = support_of(own, y, "light_y")
        row = {"scene": scene}
        for name, sigma_map in ARMS.items():
            out, info = dpir(y, own, support, pre, sigma_map)
            t = torch.from_numpy(encode(out)).permute(2, 0, 1)[None].float().div(255)
            with torch.no_grad():
                scores = {m: float(f(t)) for m, f in metrics.items()}
            row[f"own|dpir|light_y|{name}"] = (
                scores | {"reblur_common": reblur_rms(b6op, out, y, common)} | info
            )
        write(args.out, row)


def run_s(args, device):
    priors = {
        "pre": load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device),
        "a": a_drunet(device),
    }
    ids = [json.loads(x)["case"] for x in Path(args.s_rows).read_text().splitlines()]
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
        for prior in args.priors:
            for name, sigma_map in ARMS.items():
                out, info = dpir(y, op, support, priors[prior], sigma_map)
                row[f"{prior}_dpir_{name}"] = gyroblur_metrics(out.cpu(), reference) | info
        write(args.out, row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("s", "r"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--s-rows", type=Path)
    parser.add_argument("--priors", nargs="+", default=["pre", "a"])
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    device = torch.device(args.device)
    (run_s if args.mode == "s" else run_r)(args, device)


if __name__ == "__main__":
    main()
