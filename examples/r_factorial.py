#!/usr/bin/env python3
"""019 §19: attribute the October real-image gain, 2x2x2 on the 20 R monitor scenes (rule 8e283a6).

Pretrained DRUNet only. Arms = H {b6 field, own analytic} x solver {unrolled CG10, dpir CG300}
x mask {light_y, none}. NIQE-MATLAB / TopIQ (CPU) on B6-style encoded outputs; PRIMARY reblur
rms through the common B6-field operator on valid & ~light_y; secondary own-H reblur.

    python examples/r_factorial.py run --out ROWS.jsonl --panel DIR [--device mps]
    python examples/r_factorial.py summary ROWS.jsonl
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from r_eval import DATA, SHAPE, SPLITS, nr_metrics, reblur_rms  # noqa: E402
from r_eval import operator as b6_operator  # noqa: E402
from r_gyroblur_real import FLOOR, encode, load  # noqa: E402
from r_gyroblur_real import operator as own_operator  # noqa: E402
from recipe_e2e import noise, restorer  # noqa: E402
from s_fair_eval import light_y  # noqa: E402

from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, denoise, load_drunet  # noqa: E402
from gyrorestore.pnp import blind_sigma, restore_pnp  # noqa: E402

AXES = np.diag([1.0, -1.0, -1.0])  # = B6's documented CMF convention (§19 step 1(a))
ARMS = list(itertools.product(("b6", "own"), ("unrolled", "dpir"), ("light_y", "none")))
PANEL = ("005", "014", "027", "028")


def arm_name(h, solver, mask):
    return f"{h}|{solver}|{mask}"


def support_of(op, y, mask):
    valid = op.mask.cpu().numpy()
    return valid & ~light_y(y.permute(1, 2, 0).cpu()) if mask == "light_y" else valid


def solve(solver, y, op, support, unrolled, dru):
    m = torch.from_numpy(support).to(y.device)[None].expand(3, -1, -1)
    y_np = y.permute(1, 2, 0).cpu().numpy()
    with torch.no_grad():
        if solver == "unrolled":
            sigma, context = noise(y_np, support)
            return unrolled(y, sigma, op, m, context=context)[0]
        sigma = max(blind_sigma(y_np, support), FLOOR)
        return restore_pnp(y, op.forward, op.adjoint, lambda x, s: denoise(dru, x, s),
                           noise_sigma=sigma, mask=m).image  # fmt: skip


def run(args):
    device = torch.device(args.device)
    unrolled = restorer(args.drunet, None, device)
    dru = load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                      device=device)  # fmt: skip
    metrics = nr_metrics(torch.device("cpu"))
    done = set()
    if args.out.exists():
        done = {json.loads(x)["scene"] for x in args.out.read_text().splitlines()}
    args.panel.mkdir(parents=True, exist_ok=True)
    for scene in json.loads(SPLITS.read_text())["monitor"]:
        if scene in done:
            continue
        meta, y = load(args.data, scene, device)
        ops = {"b6": b6_operator(meta, "unshift", device),
               "own": own_operator(meta, AXES, SHAPE, device)[0]}  # fmt: skip
        common = support_of(ops["b6"], y, "light_y")
        common_m = torch.from_numpy(common).to(device)[None].expand(3, -1, -1)
        row = {"scene": scene}
        for h, solver, mask in ARMS:
            out = solve(solver, y, ops[h], support_of(ops[h], y, mask), unrolled, dru).clamp(0, 1)
            own_m = torch.from_numpy(support_of(ops[h], y, "light_y")).to(device)[None]
            encoded = encode(out)
            t = torch.from_numpy(encoded).permute(2, 0, 1)[None].float().div(255)
            with torch.no_grad():
                scores = {m: float(f(t)) for m, f in metrics.items()}
            scores["reblur_common"] = reblur_rms(ops["b6"], out, y, common_m)
            scores["reblur_own"] = reblur_rms(ops[h], out, y, own_m.expand(3, -1, -1))
            row[arm_name(h, solver, mask)] = scores
            if scene in PANEL:
                Image.fromarray(encoded).save(args.panel / f"{scene}_{h}_{solver}_{mask}.png")
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("ROW", json.dumps(row), flush=True)


def effects(rows, metric, draws=10_000):
    def val(r, h, s, m):
        return r[arm_name(h, s, m)][metric]

    def boot(d):
        rng = np.random.default_rng(0)
        means = [np.mean(rng.choice(d, len(d))) for _ in range(draws)]
        return {
            "mean": float(np.mean(d)),
            "ci95": [float(np.percentile(means, q)) for q in (2.5, 97.5)],
        }

    hs, ss, ms = ("b6", "own"), ("unrolled", "dpir"), ("light_y", "none")

    def avg(f, r):
        return np.mean([f(r, *c) for c in itertools.product(hs, ss, ms)])

    def own_dpir(r, m):  # the H x solver interaction at one mask level
        return (val(r, "own", "dpir", m) - val(r, "own", "unrolled", m)) - (
            val(r, "b6", "dpir", m) - val(r, "b6", "unrolled", m)
        )

    main = {
        "H(own-b6)": [
            avg(lambda r, h, s, m: val(r, "own", s, m) - val(r, "b6", s, m), r) for r in rows
        ],
        "solver(dpir-unrolled)": [
            avg(lambda r, h, s, m: val(r, h, "dpir", m) - val(r, h, "unrolled", m), r) for r in rows
        ],
        "mask(none-light_y)": [
            avg(lambda r, h, s, m: val(r, h, s, "none") - val(r, h, s, "light_y"), r) for r in rows
        ],
        "HxS": [np.mean([own_dpir(r, m) for m in ms]) for r in rows],
    }
    return {k: boot(np.array(v)) for k, v in main.items()}


def summary(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
    names = [arm_name(*a) for a in ARMS]
    metrics = [k for k in rows[0][names[0]]]
    means = {n: {m: float(np.mean([r[n][m] for r in rows])) for m in metrics} for n in names}
    out = {"scenes": len(rows), "means": means, "effects": {m: effects(rows, m) for m in metrics}}
    print(json.dumps(out, indent=1))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "summary"))
    parser.add_argument("path", nargs="?")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--drunet", default=str(Path.home() / "thesis/weights/drunet_color.pth"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    summary(args.path) if args.mode == "summary" else run(args)


if __name__ == "__main__":
    main()
