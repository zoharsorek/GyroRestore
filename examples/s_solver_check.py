#!/usr/bin/env python3
"""019 §19b: which (solver, prior) serves S and R (rule 9020f8b, committed before output).

S (smoke-dev ids, S-fair method path, light_y support): pre-unrolled CG10, pre-DPIR, A-DPIR,
pre-unrolled CG50; A-unrolled per case from the §16-smoke monitor_s50 cache. R20: own H,
pretrained, unrolled CG50 vs CG10 vs DPIR (all light_y), common B6-field-H reblur.

    python examples/s_solver_check.py s --n 50 --out ROWS.jsonl [--probe 2]
    python examples/s_solver_check.py r --out ROWS.jsonl
    python examples/s_solver_check.py b6 --n 50 --out ROWS.jsonl  # GDN, B6-fair field, same ids
    python examples/s_solver_check.py summary S_ROWS R_ROWS FACTORIAL_ROWS MONITOR_S50
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import u018_pilot  # noqa: E402
from monitor_cache import smoke_dev  # noqa: E402
from r_factorial import AXES, solve, support_of  # noqa: E402
from recipe_e2e import restorer  # noqa: E402
from s_fair_eval import SHAPE, converted, fair_field, light_y, stream, window  # noqa: E402

from gyrorestore import gyrodeblur, rsblur  # noqa: E402
from gyrorestore.benchmark import gyroblur_metrics  # noqa: E402
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402

DRUNET = Path.home() / "thesis/weights/drunet_color.pth"
A_WEIGHTS = Path.home() / "thesis/weights/s13A.pt"
ROOT = Path("data/GyroBlur-Synth")
GDN = Path.home() / "thesis/weights/gdn_synth_epoch300.pt"


def a_drunet(device):
    """s13A's fine-tuned DRUNet (the prior.* keys) in the plain DPIR denoiser."""
    dru = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    state = torch.load(A_WEIGHTS, map_location="cpu")
    dru.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("prior.")})
    return dru


def models(device):
    pre = load_drunet(DRUNET, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3, device=device)
    cg10 = restorer(str(DRUNET), None, device)
    cg50 = restorer(str(DRUNET), None, device)
    cg50.cg_steps = 50
    return pre, cg10, cg50


def timed(*solve_args):
    tick = time.perf_counter()
    out = solve(*solve_args)
    torch.mps.synchronize() if out.is_mps else None
    return out.clamp(0, 1), time.perf_counter() - tick


def run_s(args):
    device = torch.device(args.device)
    pre, cg10, cg50 = models(device)
    dru_a = a_drunet(device)
    ids = smoke_dev(50)[: args.n]
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    done = set()
    if args.out.exists():
        done = {json.loads(x)["case"] for x in args.out.read_text().splitlines()}
    for case in ids[: args.probe or None]:
        if case in done:
            continue
        observed, reference, _, _, _ = u018_pilot.dev_case(ROOT, case, starts, st, mats)
        h, w = converted(fair_field(case, *window(case, starts, st))[0], "unshift")
        op = MotionBlur(h.float().to(device), w.float().to(device), SHAPE)
        support = op.mask.cpu().numpy() & ~light_y(observed)
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        arms = {
            "pre_unrolled": ("unrolled", y, op, support, cg10, None),
            "pre_dpir": ("dpir", y, op, support, None, pre),
            "a_dpir": ("dpir", y, op, support, None, dru_a),
        }
        if not args.skip_cg50:  # 019 §19b amendment: == pre_dpir
            arms["pre_cg50"] = ("unrolled", y, op, support, cg50, None)
        row = {"case": case}
        for name, solve_args in arms.items():
            out, seconds = timed(*solve_args)
            row[name] = gyroblur_metrics(out.cpu(), reference) | {"seconds": seconds}
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("ROW", json.dumps(row), flush=True)


def run_b6(args):
    """GyroDeblurNet on the same smoke-dev ids, B6-fair (released corrupted) field."""
    device = torch.device(args.device)
    gdn = gyrodeblur.load_network(GDN, device=args.device)
    starts, st = stream(ROOT)
    mats = rsblur.matrices()
    for case in smoke_dev(50)[: args.n]:
        observed, reference, _, _, _ = u018_pilot.dev_case(ROOT, case, starts, st, mats)
        vectors = fair_field(case, *window(case, starts, st))[0]
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        f = torch.from_numpy(vectors).permute(2, 0, 1).float().contiguous().to(device)
        with torch.no_grad():
            out = gyrodeblur.predict(gdn, y, f).cpu()
        row = {"case": case, "b6_fair": gyroblur_metrics(out, reference)}
        with open(args.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print("ROW", json.dumps(row), flush=True)


def run_r(args):
    from r_eval import SHAPE as R_SHAPE
    from r_eval import SPLITS, nr_metrics, reblur_rms
    from r_eval import operator as b6_operator
    from r_gyroblur_real import encode, load
    from r_gyroblur_real import operator as own_operator

    device = torch.device(args.device)
    pre, cg10, cg50 = models(device)
    metrics = nr_metrics(torch.device("cpu"))
    for scene in json.loads(SPLITS.read_text())["monitor"]:
        meta, y = load(Path("data/GyroBlur-Real-prep"), scene, device)
        b6op, own = (
            b6_operator(meta, "unshift", device),
            own_operator(meta, AXES, R_SHAPE, device)[0],
        )
        common = torch.from_numpy(support_of(b6op, y, "light_y")).to(device)[None].expand(3, -1, -1)
        support = support_of(own, y, "light_y")
        row = {"scene": scene}
        for name, solver, model, dru in (("own|unrolled-cg50|light_y", "unrolled", cg50, None),
                                         ("own|unrolled|light_y", "unrolled", cg10, None),
                                         ("own|dpir|light_y", "dpir", None, pre)):  # fmt: skip
            out, seconds = timed(solver, y, own, support, model, dru)
            t = torch.from_numpy(encode(out)).permute(2, 0, 1)[None].float().div(255)
            with torch.no_grad():
                scores = {m: float(f(t)) for m, f in metrics.items()}
            row[name] = scores | {
                "reblur_common": reblur_rms(b6op, out, y, common),
                "seconds": seconds,
            }
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("ROW", json.dumps(row), flush=True)


def boot(d, draws=10_000):
    rng = np.random.default_rng(0)
    means = [np.mean(rng.choice(d, len(d))) for _ in range(draws)]
    return {
        "mean": float(np.mean(d)),
        "ci95": [float(np.percentile(means, q)) for q in (2.5, 97.5)],
    }


def summary(s_rows, r_rows, monitor_s50):
    s = [json.loads(x) for x in Path(s_rows).read_text().splitlines()]
    cache = {c["case"]: c for c in torch.load(monitor_s50, weights_only=False)}
    for r in s:
        r["a_unrolled"] = gyroblur_metrics(cache[r["case"]]["x_k"].float(), cache[r["case"]]["x"])
    arms = ["pre_unrolled", "pre_cg50", "pre_dpir", "a_dpir", "a_unrolled"]

    def has(a):
        return [r for r in s if a in r]

    out = {"s_n": {a: len(has(a)) for a in arms},
           "s_means": {a: {k: float(np.mean([r[a][k] for r in has(a)]))
                           for k in ("psnr_db", "ssim", "seconds") if k in has(a)[0][a]}
                       for a in arms}}  # fmt: skip
    out["s_deltas"] = {
        f"{a}-{b}": boot(np.array([r[a]["psnr_db"] - r[b]["psnr_db"] for r in has(a)]))
        for a in arms for b in ("pre_unrolled", "a_unrolled") if a != b
    }  # fmt: skip
    r = [json.loads(x) for x in Path(r_rows).read_text().splitlines()]
    names = list(r[0])[1:]
    out["r_means"] = {n: {k: float(np.mean([x[n][k] for x in r])) for k in r[0][n]} for n in names}
    base, cg50, dpir = "own|unrolled|light_y", "own|unrolled-cg50|light_y", "own|dpir|light_y"
    gain = {}
    for m in ("topiq_nr", "niqe_matlab", "reblur_common"):
        gain[m] = {"cg50": boot(np.array([x[cg50][m] - x[base][m] for x in r])),
                   "dpir": boot(np.array([x[dpir][m] - x[base][m] for x in r]))}  # fmt: skip
    out["r_gain_vs_cg10"] = gain
    out["cg50_recovers_most"] = bool(
        gain["topiq_nr"]["cg50"]["mean"] >= 2 / 3 * gain["topiq_nr"]["dpir"]["mean"]
        and gain["niqe_matlab"]["cg50"]["mean"] <= 2 / 3 * gain["niqe_matlab"]["dpir"]["mean"]
    )
    print(json.dumps(out, indent=1))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("s", "r", "b6", "summary"))
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--probe", type=int, default=0)
    parser.add_argument("--skip-cg50", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "summary":
        summary(*args.paths)
    else:
        {"s": run_s, "r": run_r, "b6": run_b6}[args.mode](args)


if __name__ == "__main__":
    main()
