#!/usr/bin/env python3
"""019 §17: our method on GyroBlur-Real with B6's own input (its field); calibration/monitor only.

PROTOCOL: docs/019-hypernet-draft.md §17 (splits, unshift gate, domain), committed before output.

  Input     y = the A6/A8 "raw" prep PNG / 255 (linear RGB, as S); B6's field from the A6 port
            (r_gyroblur_real.b6_field), decoded at 1000 x 760 with K_R = K_S22 / 4.
  H         s_fair_eval.converted(field, mode, K_R); mode from the unshift gate (median fitted |d|
            on the 10 calibration scenes <= 20 px -> "unshift", else "dense2px").
  Restore   the frozen backbone (+ refiner, if the checkpoint has refiner.*), support = valid &
            ~light_y, sigma/context as S.
  Score     outputs encoded as B6 saves them; pyiqa niqe_matlab + topiq_nr (if installed) and
            the reblur rms ||H x - y|| on support; B6 on the same scenes.

    python examples/r_eval.py gate [--data DIR]
    python examples/r_eval.py run --scenes calibration|monitor --finetuned CKPT --drunet D \
        [--gdn G] --out ROWS
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from r_gyroblur_real import K_S22, b6_field, encode, load  # noqa: E402
from recipe_e2e import noise, restorer  # noqa: E402
from s_fair_eval import converted, light_y  # noqa: E402

from gyrorestore.motion_field import decode  # noqa: E402
from gyrorestore.operator import MotionBlur  # noqa: E402

DATA = Path("data/GyroBlur-Real-prep")
SPLITS, GATE = Path("reports/gbr-splits.json"), Path("reports/gbr-unshift-gate.json")
K_R = K_S22 * np.array([[0.25], [0.25], [1.0]])  # B6's /4 map of the 4000 x 3040 crop
SHAPE, GATE_PX = (1000, 760), 20.0


def field(meta):
    """B6's real-data field, H/2 x W/2 x 16 like the released S fields."""
    return b6_field(meta, torch.device("cpu")).permute(1, 2, 0).numpy()


def decide(median):
    return "unshift" if median <= GATE_PX else "dense2px"


def gate(data):
    from shift_model_check import fit_shift

    d = {}
    for scene in json.loads(SPLITS.read_text())["calibration"]:
        meta = json.loads((data / f"{scene}.json").read_text())
        d[scene] = float(np.hypot(*fit_shift(decode(field(meta)).point_homographies, K_R)))
    median = float(np.median(list(d.values())))
    out = {"abs_d": d, "median": median, "mode": decide(median)}
    GATE.write_text(json.dumps(out, indent=1) + "\n")
    print("GATE", json.dumps(out), flush=True)
    return out


def operator(meta, mode, device):
    h, w = converted(field(meta), mode, K_R)
    return MotionBlur(h.float().to(device), w.float().to(device), SHAPE)


def restore(model, y, op):
    support = op.mask.cpu().numpy() & ~light_y(y.permute(1, 2, 0).cpu())
    sigma, context = noise(y.permute(1, 2, 0).cpu().numpy(), support)
    mask = torch.from_numpy(support).to(y.device)[None].expand(3, -1, -1)
    with torch.no_grad():
        out, _ = model(y, sigma, op, mask, context=context)
    return out, mask


def reblur_rms(op, x, y, mask):
    return float(((op.forward(x) - y) * mask).square().sum().div(mask.sum()).sqrt())


def nr_metrics(device):
    try:
        import pyiqa

        return {m: pyiqa.create_metric(m, device=device) for m in ("niqe_matlab", "topiq_nr")}
    except ImportError:
        return {}  # local Mac: NR metrics run on the VM (pyiqa there)


def selftest(args, scenes=("003", "009")):
    """§17 auditor gate: B6's NIQE-MATLAB / TopIQ on 2 calibration scenes vs A8's stored raw_b6."""
    from gyrorestore import gyrodeblur

    device = torch.device(args.device)
    a8 = {r["scene"]: r["raw_b6"] for r in map(json.loads, open("reports/gbr-repro/rows.jsonl"))}
    metrics, gdn = nr_metrics(device), gyrodeblur.load_network(args.gdn, device=args.device)
    ok = bool(metrics)
    for scene in scenes:
        meta, y = load(args.data, scene, device)
        image = gyrodeblur.predict(gdn, y, b6_field(meta, device))
        t = torch.from_numpy(encode(image)).permute(2, 0, 1)[None].float().div(255).to(device)
        with torch.no_grad():
            got = {m: float(f(t)) for m, f in metrics.items()}
        tol = {"niqe_matlab": 0.05, "topiq_nr": 0.005}
        ok &= all(abs(got[m] - a8[scene][m]) <= tol[m] for m in got) and len(got) == 2
        print("SELFTEST", scene, json.dumps({"got": got, "a8": {m: a8[scene][m] for m in tol}}))
    print("PYIQA_SELFTEST_OK" if ok else "PYIQA_SELFTEST_FAIL", flush=True)
    return ok


def run(args):
    splits = json.loads(SPLITS.read_text())
    assert args.scenes in ("calibration", "monitor"), "the sealed scenes are scored once, later"
    mode = json.loads(GATE.read_text())["mode"]
    device = torch.device(args.device)
    model = restorer(args.drunet, args.finetuned, device)
    nr_device = (
        device if device.type == "cuda" else torch.device("cpu")
    )  # NIQE needs float64 (not on MPS)
    metrics = nr_metrics(nr_device) if not args.no_nr else {}
    gdn = None
    if args.gdn:
        from gyrorestore import gyrodeblur

        gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    with open(args.out, "a") as rows:
        for scene in splits[args.scenes]:
            meta, y = load(args.data, scene, device)
            op = operator(meta, mode, device)
            ours, mask = restore(model, y, op)
            arms = {"ours": ours}
            if gdn is not None:
                b6 = b6_field(meta, device)
                arms["b6"] = gyrodeblur.predict(gdn, y, b6)
            row = {"scene": scene, "mode": mode}
            for arm, image in arms.items():
                t = torch.from_numpy(encode(image)).permute(2, 0, 1)[None].float().div(255)
                with torch.no_grad():
                    row[arm] = {m: float(f(t.to(nr_device))) for m, f in metrics.items()}
                row[arm]["reblur_rms"] = reblur_rms(op, image.clamp(0, 1), y, mask)
            rows.write(json.dumps(row) + "\n")
            print("ROW", json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("gate", "run", "selftest"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--scenes", default="calibration")
    parser.add_argument("--finetuned")
    parser.add_argument("--drunet")
    parser.add_argument("--gdn")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-nr", action="store_true", help="skip NIQE/TopIQ (selftest failed)")
    args = parser.parse_args()
    if args.mode == "selftest":
        raise SystemExit(0 if selftest(args) else 1)
    gate(args.data) if args.mode == "gate" else run(args)


if __name__ == "__main__":
    main()
