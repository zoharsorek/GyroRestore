#!/usr/bin/env python3
"""S0(a) device parity (002 G6, S0(a) device amendment): both arms on MPS vs CUDA.

Runs s0a_matched_gap.run_case unchanged on 3 NON-dev S train IDs, drawn by random.Random(3)
from the non-dev IDs on disk, and saves every output and row. --compare then reports
max |output difference| and the paired PSNR differences; PASS iff every |dPSNR| <= 0.01 dB.
The per-case seconds give the S0(a) cost estimate. No dev image is read.

    uv run --frozen python examples/s0a_device_parity.py --device mps --out-dir DIR \\
        --gdn CKPT --drunet CKPT
    uv run --frozen python examples/s0a_device_parity.py --compare DIR_MPS DIR_CUDA

Amendment (10 October 2026, before any parity output was compared; user: "we should avoid
long local tests"): the MPS half runs the B6 arm only (--gdn-only, seconds per image), so
the G6 check covers the reproduced B6 across devices. The DPIR arm, our method with no
reproduced device to match, is checked on the L4 by S0(a)'s own replay (3 reruns).
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from s0a_matched_gap import CONDITIONS, ROOT, guarded, run_case  # noqa: E402

from gyrorestore import gyrodeblur, rsblur  # noqa: E402
from gyrorestore import operator as operator_module  # noqa: E402
from gyrorestore.benchmark import K, gyroblur_metrics  # noqa: E402
from gyrorestore.data import listing
from gyrorestore.drunet import COLOR_CHECKPOINT_SHA256, load_drunet  # noqa: E402
from gyrorestore.motion_field import generate  # noqa: E402

TOLERANCE_DB = 0.01


def parity_ids():
    dev = set(json.loads(Path("reports/s-dev-split.json").read_text())["dev_ids"])
    on_disk = sorted(
        int(p.stem) for p in listing((ROOT / "train/sharp").glob("*.png")) if p.stem.isdigit()
    )
    return sorted(random.Random(3).sample([i for i in on_disk if i not in dev], 3))


def gdn_case(case, starts, stream, gdn, mats, device):
    """run_case's B6 arm alone (same inputs, field and metric): the fast local half."""

    def read(d):
        path = ROOT / f"train/{d}/{case:06d}.png"
        return np.array(Image.open(path).convert("RGB"), np.float32) / 255

    clean, sat = read("avg_blur"), read("sat_mask")
    reference = np.array(Image.open(ROOT / f"train/sharp/{case:06d}.png").convert("RGB"))
    s = starts[case - 1]
    t_ns, rates = stream[0][s : s + 11], stream[1][s : s + 11]
    field = generate(t_ns, rates, K, clean.shape[:2]).vectors
    field = torch.from_numpy(field).permute(2, 0, 1).float().contiguous().to(device)
    row, outputs = {"id": case}, {}
    for condition in CONDITIONS:
        draw = rsblur.sample(np.random.default_rng(case))
        observed = rsblur.synthesize(
            torch.from_numpy(clean), torch.from_numpy(sat), draw, mats,
            torch.Generator().manual_seed(case), noise=condition == "noisy",
        )  # fmt: skip
        y = observed.permute(2, 0, 1).float().contiguous().to(device)
        out = gyrodeblur.predict(gdn, y, field).cpu()
        outputs[f"{condition}_gdn"] = out
        row[f"{condition}_gdn_psnr"] = gyroblur_metrics(out, reference)["psnr_db"]
    return row, outputs


def run(args):
    if args.cache_entries is not None:
        operator_module.CACHE_ENTRIES = args.cache_entries
    device = torch.device(args.device)
    starts = [int(x) for x in (ROOT / "train/GyroBlur-Synth_train_starting_point.txt")
              .read_text().split()]  # fmt: skip
    lines = [line.split() for line in (ROOT / "gyro_train.txt").read_text().splitlines()]
    stream = (np.array([int(r[0]) for r in lines], np.int64),
              np.array([[float(v) for v in r[1:]] for r in lines]))  # fmt: skip
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    models = (
        gdn,
        load_drunet(args.drunet, expected_sha256=COLOR_CHECKPOINT_SHA256, channels=3,
                    device=device),
        rsblur.matrices(),
    )  # fmt: skip
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in parity_ids():
        began = time.perf_counter()
        if args.gdn_only:
            row, outputs = gdn_case(case, starts, stream, gdn, models[2], device)
        else:
            row, outputs = guarded(
                lambda ctx, c=case: run_case(c, starts, stream, models, device, ctx), case, device
            )
        row["seconds"] = time.perf_counter() - began
        rows.append(row)
        print(case, f"{row['seconds']:.0f} s", flush=True)
        if outputs is not None:
            arrays = {k: v.numpy() for k, v in outputs.items()}
            np.savez(args.out_dir / f"{case:06d}.npz", **arrays)
    (args.out_dir / "rows.json").write_text(
        json.dumps({"device": str(device), "rows": rows}, indent=1) + "\n"
    )


def compare(left, right):
    a, b = (json.loads((d / "rows.json").read_text()) for d in (left, right))
    result = {"devices": [a["device"], b["device"]], "cases": [], "tolerance_db": TOLERANCE_DB}
    for ra, rb in zip(a["rows"], b["rows"], strict=True):
        assert ra["id"] == rb["id"]
        oa, ob = (np.load(d / f"{ra['id']:06d}.npz") for d in (left, right))
        scored = ("_psnr", "_support", "_border", "_light")
        dpsnr = {k: rb[k] - ra[k] for k in ra if k.endswith(scored)
                 and ra[k] is not None and rb.get(k) is not None}  # fmt: skip
        result["cases"].append({
            "id": ra["id"],
            "max_abs_output_difference": max(
                float(np.abs(oa[k] - ob[k]).max()) for k in set(oa.files) & set(ob.files)
            ),
            "psnr_differences": dpsnr,
            "seconds": [ra["seconds"], rb["seconds"]],
        })  # fmt: skip
    worst = max(abs(v) for c in result["cases"] for v in c["psnr_differences"].values())
    result["max_abs_dpsnr_db"] = worst
    result["verdict"] = "PASS" if worst <= TOLERANCE_DB else "FAIL"
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=Path, nargs=2)
    parser.add_argument("--gdn")
    parser.add_argument("--drunet")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--cache-entries", type=int, default=None)
    parser.add_argument("--gdn-only", action="store_true", help="B6 arm only (local MPS half)")
    args = parser.parse_args()
    compare(*args.compare) if args.compare else run(args)


if __name__ == "__main__":
    main()
